/* darklearn/_darkcore.c — DarkCore's optional C core.
 *
 * Same kernels as darkcore.py, in C: tiled matmul (float, row-major,
 * block 32, i-k-j order), fused linear+ReLU, the fused SGD step, and
 * the two matmuls a tape backward needs for C = A @ B (G @ B.T and
 * A.T @ G, in one call) — plus the same pair for C = A @ B.T
 * (``matmul_t_grads``), which ``Tensor.matmul_t``'s backward uses,
 * and the ``matmul_t`` forward itself (A @ B.T, no transposed copy),
 * plus the two elementwise products a mul backward needs
 * (``mul_grads``: G * B and G * A in one call), the in-place
 * grad accumulation (``accum``: dst[i] += src[i]), and the column
 * sums a broadcast grad reduction needs (``reduce_rows``), plus the
 * one grad a fused GELU backward needs (``gelu_grads``: the analytic
 * derivative from the upstream grad, the live input and the saved
 * tanh(u) values), plus the broadcast elementwise forward
 * (``broadcast_op``: out[i] = a[i] OP b[i % cols] — the bias-add),
 * plus the GELU forward (``gelu_fwd``: out and the saved tanh(u)
 * in one call, for the fused ``Tensor.gelu`` op), plus the scalar
 * grad (``scalar_grad``: g*s or g/s in one call — the scalar
 * mul/div backward), plus the LayerNorm forward (``layer_norm_fwd``:
 * per-row mean/var normalisation in one call, returning out, the
 * saved x_hat and the per-row inverse stds), plus the softmax grad
 * (``softmax_grads``: the Jacobian applied to the upstream grad,
 * per slice, row-wise or column-wise), plus the narrow grad
 * scatter (``narrow_grad``: the upstream grad scattered into the
 * sliced block of a zeroed buffer — a plain copy, bit-identical
 * to the Python scatter), plus the tanh forward (``tanh_fwd``:
 * elementwise tanh in one call, for the tape's ``tanh`` op and
 * the GELU it is built from), plus the unary elementwise forward
 * (``unary_fwd``: exp / log / neg / tanh in one call, for
 * ``Tensor.exp`` / ``log`` / ``__neg__`` / ``tanh`` — the last
 * Python list-comps in the tiny-LM epoch's forward, CrossEntropyLoss
 * and BCELoss live on exp/log) and its grad (``unary_grads``:
 * g*exp(x) / g/x / -g / g*(1-tanh(x)^2) in one call, recomputed
 * from the input so the grad keeps the old float64 values).
 * No external libraries, only the C stdlib and the CPython C API.
 *
 * Inputs/outputs cross the boundary as raw float32 bytes: the Python
 * side passes array('f') objects (buffer protocol) and gets `bytes`
 * back, which it wraps with array('f').frombytes(). That keeps this
 * file free of any knowledge of darklearn's Python classes.
 *
 * The C core is strictly optional: if it is not built, darkcore.py
 * falls back to the pure-Python kernels with no error. Build with:
 *     python3 scripts/build_c.py
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <float.h>
#include <math.h>
#include <string.h>

/* --- helpers ---------------------------------------------------------- */

static int
get_float_buffer(PyObject *obj, Py_buffer *buf, const char *name)
{
    if (PyObject_GetBuffer(obj, buf, PyBUF_SIMPLE) < 0) {
        PyErr_Format(PyExc_TypeError, "%s must support the buffer protocol", name);
        return -1;
    }
    if (buf->len % 4 != 0) {
        PyBuffer_Release(buf);
        PyErr_Format(PyExc_ValueError, "%s length is not a multiple of 4 bytes", name);
        return -1;
    }
    return 0;
}

static int
check_len(Py_buffer *buf, Py_ssize_t need, const char *name)
{
    if (buf->len < need * (Py_ssize_t)sizeof(float)) {
        PyErr_Format(PyExc_ValueError,
                     "%s too short: need %zd float32 elements, got %zd bytes",
                     name, need, buf->len);
        return -1;
    }
    return 0;
}

/* --- tiled matmul ----------------------------------------------------- */
/* matmul(a, b, m, k, n, block=32) -> bytes of shape (m, n), float32.
 * a: (m, k), b: (k, n), both row-major. i-k-j order, tiles of `block`.
 */
static PyObject *
darkcore_matmul(PyObject *self, PyObject *args)
{
    PyObject *a_obj, *b_obj;
    Py_ssize_t m, k, n;
    long block = 32;
    if (!PyArg_ParseTuple(args, "OOnnn|l", &a_obj, &b_obj, &m, &k, &n, &block))
        return NULL;
    if (m < 0 || k < 0 || n < 0 || block <= 0) {
        PyErr_SetString(PyExc_ValueError, "m, k, n must be >= 0 and block > 0");
        return NULL;
    }

    Py_buffer a_buf, b_buf;
    if (get_float_buffer(a_obj, &a_buf, "a") < 0) return NULL;
    if (get_float_buffer(b_obj, &b_buf, "b") < 0) {
        PyBuffer_Release(&a_buf);
        return NULL;
    }
    if (check_len(&a_buf, m * k, "a") < 0 ||
        check_len(&b_buf, k * n, "b") < 0) {
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(NULL, m * n * (Py_ssize_t)sizeof(float));
    if (out == NULL) {
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }
    float *a = (float *)a_buf.buf;
    float *b = (float *)b_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);
    memset(o, 0, (size_t)(m * n * sizeof(float)));

    for (Py_ssize_t ii = 0; ii < m; ii += block) {
        Py_ssize_t i_end = ii + block < m ? ii + block : m;
        for (Py_ssize_t kk = 0; kk < k; kk += block) {
            Py_ssize_t k_end = kk + block < k ? kk + block : k;
            for (Py_ssize_t jj = 0; jj < n; jj += block) {
                Py_ssize_t j_end = jj + block < n ? jj + block : n;
                for (Py_ssize_t i = ii; i < i_end; i++) {
                    float *o_row = o + i * n;
                    const float *a_row = a + i * k;
                    for (Py_ssize_t k2 = kk; k2 < k_end; k2++) {
                        float aik = a_row[k2];
                        const float *b_row = b + k2 * n;
                        for (Py_ssize_t j = jj; j < j_end; j++)
                            o_row[j] += aik * b_row[j];
                    }
                }
            }
        }
    }

    PyBuffer_Release(&a_buf);
    PyBuffer_Release(&b_buf);
    return out;
}

/* --- matmul_t forward ------------------------------------------------- */
/* matmul_t(a, b, m, k, n) -> bytes of shape (m, n), float32.
 * a: (m, k), b: (n, k), both row-major. out[i,j] = sum_k a[i,k]*b[j,k]
 * — the forward of ``Tensor.matmul_t`` (``self @ other.T``) without
 * materialising the transpose. Day 16's profile made the matmul_t
 * forward the top cProfile sink (13.5s own over 6,030 calls, after
 * the C grads fixed its backward), so this is the C path for it.
 * Double accumulation in k order, the same order as the Python
 * loops in ``Tensor.matmul_t``, so results match them to float32
 * rounding. Zero-size dims return empty bytes.
 */
static PyObject *
darkcore_matmul_t(PyObject *self, PyObject *args)
{
    PyObject *a_obj, *b_obj;
    Py_ssize_t m, k, n;
    if (!PyArg_ParseTuple(args, "OOnnn", &a_obj, &b_obj, &m, &k, &n))
        return NULL;
    if (m < 0 || k < 0 || n < 0) {
        PyErr_SetString(PyExc_ValueError, "m, k, n must be >= 0");
        return NULL;
    }

    Py_buffer a_buf, b_buf;
    if (get_float_buffer(a_obj, &a_buf, "a") < 0) return NULL;
    if (get_float_buffer(b_obj, &b_buf, "b") < 0) {
        PyBuffer_Release(&a_buf);
        return NULL;
    }
    if (check_len(&a_buf, m * k, "a") < 0 ||
        check_len(&b_buf, n * k, "b") < 0) {
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, m * n * (Py_ssize_t)sizeof(float));
    if (out == NULL) {
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }
    float *a = (float *)a_buf.buf;
    float *b = (float *)b_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);

    for (Py_ssize_t i = 0; i < m; i++) {
        for (Py_ssize_t j = 0; j < n; j++) {
            double s = 0.0;
            for (Py_ssize_t k2 = 0; k2 < k; k2++)
                s += (double)a[i * k + k2] * (double)b[j * k + k2];
            o[i * n + j] = (float)s;
        }
    }

    PyBuffer_Release(&a_buf);
    PyBuffer_Release(&b_buf);
    return out;
}

/* --- matmul_fwd forward ------------------------------------------------- */
/* matmul_fwd(a, b, m, k, n) -> bytes of shape (m, n), float32.
 * a: (m, k), b: (k, n), both row-major. out[i,j] = sum_k a[i,k]*b[k,j]
 * — the forward of ``Tensor.__matmul__`` (``self @ other``). Double
 * accumulation in k order, the same order as the Python loops in
 * ``Tensor.__matmul__``, so results match them to float32 rounding.
 * The tiled ``matmul`` kernel accumulates in float32, which drifts
 * ~1e-3 at n=128 — too coarse for a forward the training parity
 * checks compare at 1e-5 — so this is the plain i-j loop, like
 * ``matmul_t`` (Day 17 made the same call for the matmul_t
 * forward). Zero-size dims return empty bytes.
 */
static PyObject *
darkcore_matmul_fwd(PyObject *self, PyObject *args)
{
    PyObject *a_obj, *b_obj;
    Py_ssize_t m, k, n;
    if (!PyArg_ParseTuple(args, "OOnnn", &a_obj, &b_obj, &m, &k, &n))
        return NULL;
    if (m < 0 || k < 0 || n < 0) {
        PyErr_SetString(PyExc_ValueError, "m, k, n must be >= 0");
        return NULL;
    }

    Py_buffer a_buf, b_buf;
    if (get_float_buffer(a_obj, &a_buf, "a") < 0) return NULL;
    if (get_float_buffer(b_obj, &b_buf, "b") < 0) {
        PyBuffer_Release(&a_buf);
        return NULL;
    }
    if (check_len(&a_buf, m * k, "a") < 0 ||
        check_len(&b_buf, k * n, "b") < 0) {
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, m * n * (Py_ssize_t)sizeof(float));
    if (out == NULL) {
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }
    float *a = (float *)a_buf.buf;
    float *b = (float *)b_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);

    for (Py_ssize_t i = 0; i < m; i++) {
        for (Py_ssize_t j = 0; j < n; j++) {
            double s = 0.0;
            for (Py_ssize_t k2 = 0; k2 < k; k2++)
                s += (double)a[i * k + k2] * (double)b[k2 * n + j];
            o[i * n + j] = (float)s;
        }
    }

    PyBuffer_Release(&a_buf);
    PyBuffer_Release(&b_buf);
    return out;
}

/* --- matmul grads ----------------------------------------------------- */
/* matmul_grads(g, a, b, m, k, n) -> (grad_a_bytes, grad_b_bytes)
 * The two matmuls a tape backward needs for C = A @ B, given the
 * upstream grad G of shape (m, n):
 *   grad_a = G @ B.T   (m, k): sum_j G[i,j] * B[k2,j]
 *   grad_b = A.T @ G   (k, n): sum_i A[i,k2] * G[i,j]
 * Both are computed in one call (one Python->C crossing per record)
 * with double accumulation, stored as float32 — the same rounding as
 * the Python rows kernel (sum(map(mul, ...)) accumulates in double
 * and stores to float32). Zero-size dims return empty bytes.
 */
static PyObject *
darkcore_matmul_grads(PyObject *self, PyObject *args)
{
    PyObject *g_obj, *a_obj, *b_obj;
    Py_ssize_t m, k, n;
    if (!PyArg_ParseTuple(args, "OOOnnn", &g_obj, &a_obj, &b_obj,
                          &m, &k, &n))
        return NULL;
    if (m < 0 || k < 0 || n < 0) {
        PyErr_SetString(PyExc_ValueError, "m, k, n must be >= 0");
        return NULL;
    }

    Py_buffer g_buf, a_buf, b_buf;
    if (get_float_buffer(g_obj, &g_buf, "g") < 0) return NULL;
    if (get_float_buffer(a_obj, &a_buf, "a") < 0) {
        PyBuffer_Release(&g_buf);
        return NULL;
    }
    if (get_float_buffer(b_obj, &b_buf, "b") < 0) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&a_buf);
        return NULL;
    }
    if (check_len(&g_buf, m * n, "g") < 0 ||
        check_len(&a_buf, m * k, "a") < 0 ||
        check_len(&b_buf, k * n, "b") < 0) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }

    PyObject *ga_out = PyBytes_FromStringAndSize(
        NULL, m * k * (Py_ssize_t)sizeof(float));
    PyObject *gb_out = PyBytes_FromStringAndSize(
        NULL, k * n * (Py_ssize_t)sizeof(float));
    if (ga_out == NULL || gb_out == NULL) {
        Py_XDECREF(ga_out);
        Py_XDECREF(gb_out);
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }
    float *g = (float *)g_buf.buf;
    float *a = (float *)a_buf.buf;
    float *b = (float *)b_buf.buf;
    float *ga = (float *)PyBytes_AS_STRING(ga_out);
    float *gb = (float *)PyBytes_AS_STRING(gb_out);

    for (Py_ssize_t i = 0; i < m; i++) {
        for (Py_ssize_t k2 = 0; k2 < k; k2++) {
            double s = 0.0;
            for (Py_ssize_t j = 0; j < n; j++)
                s += (double)g[i * n + j] * (double)b[k2 * n + j];
            ga[i * k + k2] = (float)s;
        }
    }
    for (Py_ssize_t k2 = 0; k2 < k; k2++) {
        for (Py_ssize_t j = 0; j < n; j++) {
            double s = 0.0;
            for (Py_ssize_t i = 0; i < m; i++)
                s += (double)a[i * k + k2] * (double)g[i * n + j];
            gb[k2 * n + j] = (float)s;
        }
    }

    PyBuffer_Release(&g_buf);
    PyBuffer_Release(&a_buf);
    PyBuffer_Release(&b_buf);
    PyObject *res = PyTuple_Pack(2, ga_out, gb_out);
    Py_DECREF(ga_out);
    Py_DECREF(gb_out);
    return res;
}

/* --- matmul_t grads --------------------------------------------------- */
/* matmul_t_grads(g, a, b, m, k, n) -> (grad_a_bytes, grad_b_bytes)
 * The two matmuls ``Tensor.matmul_t``'s backward needs for
 * C = A @ B.T, given the upstream grad G of shape (m, n), A (m, k),
 * B (n, k):
 *   grad_a = G @ B    (m, k): sum_j G[i,j] * B[j,k2]
 *   grad_b = G.T @ A  (n, k): sum_i G[i,j] * A[i,k2]
 * One call for both grads, double accumulation, stored as float32 —
 * the same rounding as ``matmul_grads`` and the Python loops in
 * ``matmul_t._bw``. Day 15's profile made this backward the top
 * cProfile sink (two O(m*n*k) Python grad loops per call), so this
 * is the C path for it; the Python loops stay as the fallback.
 * Day 26: the two grads are accumulated in one fused i, j, k2 pass
 * over double buffers (one read of G per (i, j), both operands
 * row-sequential) instead of two strided passes — the per-element
 * summation order is unchanged, so the results are bit-identical
 * to the two-pass kernel.
 */
static PyObject *
darkcore_matmul_t_grads(PyObject *self, PyObject *args)
{
    PyObject *g_obj, *a_obj, *b_obj;
    Py_ssize_t m, k, n;
    if (!PyArg_ParseTuple(args, "OOOnnn", &g_obj, &a_obj, &b_obj,
                          &m, &k, &n))
        return NULL;
    if (m < 0 || k < 0 || n < 0) {
        PyErr_SetString(PyExc_ValueError, "m, k, n must be >= 0");
        return NULL;
    }

    Py_buffer g_buf, a_buf, b_buf;
    if (get_float_buffer(g_obj, &g_buf, "g") < 0) return NULL;
    if (get_float_buffer(a_obj, &a_buf, "a") < 0) {
        PyBuffer_Release(&g_buf);
        return NULL;
    }
    if (get_float_buffer(b_obj, &b_buf, "b") < 0) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&a_buf);
        return NULL;
    }
    if (check_len(&g_buf, m * n, "g") < 0 ||
        check_len(&a_buf, m * k, "a") < 0 ||
        check_len(&b_buf, n * k, "b") < 0) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }

    PyObject *ga_out = PyBytes_FromStringAndSize(
        NULL, m * k * (Py_ssize_t)sizeof(float));
    PyObject *gb_out = PyBytes_FromStringAndSize(
        NULL, n * k * (Py_ssize_t)sizeof(float));
    if (ga_out == NULL || gb_out == NULL) {
        Py_XDECREF(ga_out);
        Py_XDECREF(gb_out);
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }
    float *g = (float *)g_buf.buf;
    float *a = (float *)a_buf.buf;
    float *b = (float *)b_buf.buf;
    float *ga = (float *)PyBytes_AS_STRING(ga_out);
    float *gb = (float *)PyBytes_AS_STRING(gb_out);

    /* Day 26: one fused pass over double accumulators instead of
     * two strided passes. The old kernel computed grad_a with an
     * inner loop over j that read B strided by k, and grad_b with
     * an inner loop over i that read G strided by n — at the
     * epoch's dominant head shape (8, 16) @ (384, 16).T that is
     * 49k strided reads for grad_b alone. The fused pass loops
     * i, j, k2: for fixed (i, k2) the grad_a terms arrive in j
     * ascending order, and for fixed (j, k2) the grad_b terms
     * arrive in i ascending order — exactly the summation order
     * of the two old loops, so the double sums are identical
     * term by term and the results are bit-identical to the old
     * kernel (and to the Python loops). The accumulators are
     * zeroed doubles, so each element starts from the same 0.0
     * the old per-element ``double s = 0.0`` started from.
     * Both operands are read row-sequentially now, and G is
     * hoisted out of the inner loop. */
    double *ga_acc = (double *)PyMem_Malloc(
        (m * k > 0 ? m * k : 1) * sizeof(double));
    double *gb_acc = (double *)PyMem_Malloc(
        (n * k > 0 ? n * k : 1) * sizeof(double));
    if (ga_acc == NULL || gb_acc == NULL) {
        PyMem_Free(ga_acc);
        PyMem_Free(gb_acc);
        Py_DECREF(ga_out);
        Py_DECREF(gb_out);
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return PyErr_NoMemory();
    }
    memset(ga_acc, 0, (size_t)(m * k * sizeof(double)));
    memset(gb_acc, 0, (size_t)(n * k * sizeof(double)));
    for (Py_ssize_t i = 0; i < m; i++) {
        for (Py_ssize_t j = 0; j < n; j++) {
            double gij = (double)g[i * n + j];
            const float *brow = b + j * k;
            const float *arow = a + i * k;
            double *garow = ga_acc + i * k;
            double *gbrow = gb_acc + j * k;
            for (Py_ssize_t k2 = 0; k2 < k; k2++) {
                garow[k2] += gij * (double)brow[k2];
                gbrow[k2] += gij * (double)arow[k2];
            }
        }
    }
    for (Py_ssize_t i = 0; i < m * k; i++)
        ga[i] = (float)ga_acc[i];
    for (Py_ssize_t i = 0; i < n * k; i++)
        gb[i] = (float)gb_acc[i];
    PyMem_Free(ga_acc);
    PyMem_Free(gb_acc);

    PyBuffer_Release(&g_buf);
    PyBuffer_Release(&a_buf);
    PyBuffer_Release(&b_buf);
    PyObject *res = PyTuple_Pack(2, ga_out, gb_out);
    Py_DECREF(ga_out);
    Py_DECREF(gb_out);
    return res;
}

/* --- elementwise mul grads -------------------------------------------- */
/* mul_grads(g, a, b, n) -> (grad_a_bytes, grad_b_bytes)
 * The two elementwise products a ``Tensor.__mul__`` backward needs
 * for C = A * B (same shape, n elements), given the upstream grad G:
 *   grad_a = G * B, grad_b = G * A
 * One call for both grads — Day 18's profile made ``__mul__._bw``
 * the top cProfile sink of a tiny-LM epoch (1.80s own over 3,216
 * calls, the Python list comps building the two grad products).
 * Each product is a single float multiply, computed in double and
 * stored as float32 — the same rounding as the Python list comps
 * (``float(gv) * bv`` in double, then into ``array('f')``).
 * Zero-size inputs return empty bytes. The broadcast cases keep the
 * Python path: the caller only uses this kernel when both operands
 * have the same shape as the output.
 */
static PyObject *
darkcore_mul_grads(PyObject *self, PyObject *args)
{
    PyObject *g_obj, *a_obj, *b_obj;
    Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "OOOn", &g_obj, &a_obj, &b_obj, &n))
        return NULL;
    if (n < 0) {
        PyErr_SetString(PyExc_ValueError, "n must be >= 0");
        return NULL;
    }

    Py_buffer g_buf, a_buf, b_buf;
    if (get_float_buffer(g_obj, &g_buf, "g") < 0) return NULL;
    if (get_float_buffer(a_obj, &a_buf, "a") < 0) {
        PyBuffer_Release(&g_buf);
        return NULL;
    }
    if (get_float_buffer(b_obj, &b_buf, "b") < 0) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&a_buf);
        return NULL;
    }
    if (check_len(&g_buf, n, "g") < 0 ||
        check_len(&a_buf, n, "a") < 0 ||
        check_len(&b_buf, n, "b") < 0) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }

    PyObject *ga_out = PyBytes_FromStringAndSize(
        NULL, n * (Py_ssize_t)sizeof(float));
    PyObject *gb_out = PyBytes_FromStringAndSize(
        NULL, n * (Py_ssize_t)sizeof(float));
    if (ga_out == NULL || gb_out == NULL) {
        Py_XDECREF(ga_out);
        Py_XDECREF(gb_out);
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }
    float *g = (float *)g_buf.buf;
    float *a = (float *)a_buf.buf;
    float *b = (float *)b_buf.buf;
    float *ga = (float *)PyBytes_AS_STRING(ga_out);
    float *gb = (float *)PyBytes_AS_STRING(gb_out);

    for (Py_ssize_t i = 0; i < n; i++) {
        ga[i] = (float)((double)g[i] * (double)b[i]);
        gb[i] = (float)((double)g[i] * (double)a[i]);
    }

    PyBuffer_Release(&g_buf);
    PyBuffer_Release(&a_buf);
    PyBuffer_Release(&b_buf);
    PyObject *res = PyTuple_Pack(2, ga_out, gb_out);
    Py_DECREF(ga_out);
    Py_DECREF(gb_out);
    return res;
}

/* --- broadcast mul grads ------------------------------------------------- */
/* mul_grads_broadcast(g, a, b, rows, cols) -> (bytes, bytes)
 * Both grads for C = A * B where A is (rows, cols) and B is (cols,)
 * — the LayerNorm gamma broadcast (``(m, n) * (n,)``). grad_a is
 * (rows, cols), grad_a[i] = g[i] * b[i % cols]; grad_b is (cols,),
 * grad_b[j] = sum_r g[r*cols+j] * a[r*cols+j], accumulated in row
 * order — the same order as the Python reduce loop in
 * Tensor.__mul__._bw's broadcast branch via _reduce_grad. Each
 * product of grad_b is rounded to float32 BEFORE the sum, because
 * the Python path stores the products in an array('f') and only
 * then sums them; summing the double products first differs by
 * ~1 ulp (Day 25 fix). Each element is computed in double and
 * stored as float32 — the same rounding as the Python list comps.
 * Zero-size inputs return empty bytes.
 */
static PyObject *
darkcore_mul_grads_broadcast(PyObject *self, PyObject *args)
{
    PyObject *g_obj, *a_obj, *b_obj;
    Py_ssize_t rows, cols;
    if (!PyArg_ParseTuple(args, "OOOnn", &g_obj, &a_obj, &b_obj, &rows,
                          &cols))
        return NULL;
    if (rows < 0 || cols < 0) {
        PyErr_SetString(PyExc_ValueError, "rows and cols must be >= 0");
        return NULL;
    }

    Py_buffer g_buf, a_buf, b_buf;
    if (get_float_buffer(g_obj, &g_buf, "g") < 0) return NULL;
    if (get_float_buffer(a_obj, &a_buf, "a") < 0) {
        PyBuffer_Release(&g_buf);
        return NULL;
    }
    if (get_float_buffer(b_obj, &b_buf, "b") < 0) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&a_buf);
        return NULL;
    }
    if (check_len(&g_buf, rows * cols, "g") < 0 ||
        check_len(&a_buf, rows * cols, "a") < 0 ||
        check_len(&b_buf, cols, "b") < 0) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }

    PyObject *ga_out = PyBytes_FromStringAndSize(
        NULL, rows * cols * (Py_ssize_t)sizeof(float));
    PyObject *gb_out = PyBytes_FromStringAndSize(
        NULL, cols * (Py_ssize_t)sizeof(float));
    if (ga_out == NULL || gb_out == NULL) {
        Py_XDECREF(ga_out);
        Py_XDECREF(gb_out);
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }
    float *g = (float *)g_buf.buf;
    float *a = (float *)a_buf.buf;
    float *b = (float *)b_buf.buf;
    float *ga = (float *)PyBytes_AS_STRING(ga_out);
    float *gb = (float *)PyBytes_AS_STRING(gb_out);

    for (Py_ssize_t i = 0; i < rows * cols; i++)
        ga[i] = (float)((double)g[i] * (double)b[i % cols]);
    /* grad_b accumulates in double, in row order per column, and
     * is stored as float32 once at the end — but each product is
     * rounded to float32 FIRST, because that is what the Python
     * path does: ``__mul__._bw`` builds the product list, stores
     * it in an ``array('f')`` (one float32 rounding per product),
     * and only then sums it in ``_reduce_grad``. The first draft
     * of this kernel summed the double products and stored once
     * (Day 24's comment claimed that matched the Python loop —
     * it does not: the products are rounded before the sum, so
     * the two differ by ~1 ulp on the gamma grads, and that 1
     * ulp flips the tiny-LM trajectory, the same chaos Day 20
     * documented). Rounding each product here makes the kernel
     * bit-identical to the Python path. */
    for (Py_ssize_t j = 0; j < cols; j++) {
        double acc = 0.0;
        for (Py_ssize_t r = 0; r < rows; r++)
            acc += (double)(float)((double)g[r * cols + j] *
                                   (double)a[r * cols + j]);
        gb[j] = (float)acc;
    }

    PyBuffer_Release(&g_buf);
    PyBuffer_Release(&a_buf);
    PyBuffer_Release(&b_buf);
    PyObject *res = PyTuple_Pack(2, ga_out, gb_out);
    Py_DECREF(ga_out);
    Py_DECREF(gb_out);
    return res;
}

/* --- GELU grad -------------------------------------------------------- */
/* gelu_grads(g, x, t, n, c, a) -> bytes
 * The one grad a fused tape GELU backward needs, given the upstream
 * grad G, the live input X and the tanh(u) values T saved by forward:
 *   grad = G * (0.5*(1+T) + 0.5*X*(1-T^2)*c*(1+3*a*X^2))
 * — the analytic derivative of exact-tanh GELU, 0.5*x*(1+tanh(u)),
 * u = c*(x+a*x^3), with c = sqrt(2/pi) and a = 0.044715 passed in
 * from Python (the same constants as nn.GELU) so this file keeps no
 * copy of them. Day 21's profile made the GELU backward the biggest
 * remaining Python branch in a tape TransformerBlock step (0.166 ms
 * in isolation, 4.2% of a 3.94 ms step). Computed in double and
 * stored as float32 — the same rounding as the Python loop in
 * Tape.backward's OP_GELU branch. Zero-size inputs return empty
 * bytes.
 */
static PyObject *
darkcore_gelu_grads(PyObject *self, PyObject *args)
{
    PyObject *g_obj, *x_obj, *t_obj;
    Py_ssize_t n;
    double c, a;
    if (!PyArg_ParseTuple(args, "OOOndd", &g_obj, &x_obj, &t_obj,
                          &n, &c, &a))
        return NULL;
    if (n < 0) {
        PyErr_SetString(PyExc_ValueError, "n must be >= 0");
        return NULL;
    }

    Py_buffer g_buf, x_buf, t_buf;
    if (get_float_buffer(g_obj, &g_buf, "g") < 0) return NULL;
    if (get_float_buffer(x_obj, &x_buf, "x") < 0) {
        PyBuffer_Release(&g_buf);
        return NULL;
    }
    if (get_float_buffer(t_obj, &t_buf, "t") < 0) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&x_buf);
        return NULL;
    }
    if (check_len(&g_buf, n, "g") < 0 ||
        check_len(&x_buf, n, "x") < 0 ||
        check_len(&t_buf, n, "t") < 0) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&x_buf);
        PyBuffer_Release(&t_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, n * (Py_ssize_t)sizeof(float));
    if (out == NULL) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&x_buf);
        PyBuffer_Release(&t_buf);
        return NULL;
    }
    float *g = (float *)g_buf.buf;
    float *x = (float *)x_buf.buf;
    float *t = (float *)t_buf.buf;
    float *s = (float *)PyBytes_AS_STRING(out);

    for (Py_ssize_t i = 0; i < n; i++) {
        double xi = (double)x[i];
        double ti = (double)t[i];
        s[i] = (float)((double)g[i]
                       * (0.5 * (1.0 + ti)
                          + 0.5 * xi * (1.0 - ti * ti)
                          * c * (1.0 + 3.0 * a * xi * xi)));
    }

    PyBuffer_Release(&g_buf);
    PyBuffer_Release(&x_buf);
    PyBuffer_Release(&t_buf);
    return out;
}

/* --- GELU forward ------------------------------------------------------- */
/* gelu_fwd(x, n, c, a) -> (out_bytes, t_bytes)
 * The exact-tanh GELU forward in one call, for ``Tensor.gelu``:
 *   u = c*(x + a*x^3), t = tanh(u), out = 0.5*x*(1+t)
 * with c = sqrt(2/pi) and a = 0.044715 passed in from Python (the
 * same constants as nn.GELU) so this file keeps no copy of them.
 * Returns both the output and the tanh values — backward needs the
 * saved ``t`` (see ``gelu_grads``). Day 22's profile made
 * ``GELU.forward`` 0.585s cumulative per tiny-LM epoch: seven
 * composed Tensor ops (pow, muls, adds, tanh) per call, each with
 * its own graph node and list comp. The fused op is one node and
 * one C call. Computed in double and stored as float32 — the same
 * rounding as the Python loop in ``Tensor.gelu``. Zero-size inputs
 * return two empty byte strings. Needs libm (tanh); build_c.py
 * links -lm.
 */
static PyObject *
darkcore_gelu_fwd(PyObject *self, PyObject *args)
{
    PyObject *x_obj;
    Py_ssize_t n;
    double c, a;
    if (!PyArg_ParseTuple(args, "Ondd", &x_obj, &n, &c, &a))
        return NULL;
    if (n < 0) {
        PyErr_SetString(PyExc_ValueError, "n must be >= 0");
        return NULL;
    }

    Py_buffer x_buf;
    if (get_float_buffer(x_obj, &x_buf, "x") < 0) return NULL;
    if (check_len(&x_buf, n, "x") < 0) {
        PyBuffer_Release(&x_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, n * (Py_ssize_t)sizeof(float));
    PyObject *t_out = PyBytes_FromStringAndSize(
        NULL, n * (Py_ssize_t)sizeof(float));
    if (out == NULL || t_out == NULL) {
        Py_XDECREF(out);
        Py_XDECREF(t_out);
        PyBuffer_Release(&x_buf);
        return NULL;
    }
    float *x = (float *)x_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);
    float *t = (float *)PyBytes_AS_STRING(t_out);

    for (Py_ssize_t i = 0; i < n; i++) {
        double xi = (double)x[i];
        double ti = tanh(c * (xi + a * xi * xi * xi));
        t[i] = (float)ti;
        o[i] = (float)(0.5 * xi * (1.0 + ti));
    }

    PyBuffer_Release(&x_buf);
    PyObject *res = PyTuple_Pack(2, out, t_out);
    Py_DECREF(out);
    Py_DECREF(t_out);
    return res;
}

/* --- layer_norm forward ------------------------------------------------- */
/* layer_norm_fwd(x, rows, cols, eps) -> (out_bytes, x_hat_bytes, inv_bytes)
 * Per-row LayerNorm for a (rows, cols) float32 input, row-major:
 *   mean = sum_r(x) / cols, var = sum_r((x - mean)^2) / cols,
 *   inv_std = 1 / sqrt(var + eps),
 *   out = x_hat = (x - mean) * inv_std
 * Returns the output, the normalised values (the same numbers, a
 * separate buffer — backward reads them as the saved x_hat) and the
 * per-row inverse stds. Day 24's profile made ``Tensor.layer_norm``
 * the forward phase's top own-time sink (0.400s over 1,608 calls
 * per tiny-LM epoch — the Python mean/var loops). Each row's mean
 * and variance accumulate in double in element order, with plain
 * sequential adds — the same as the explicit loops in
 * ``Tensor.layer_norm``'s Python path, which must NOT use
 * ``sum()``: CPython 3.12's sum() is Neumaier-compensated and
 * differs from a naive add by 1 ulp on some inputs (Day 25 fix).
 * Stored as float32, so results match the Python loops
 * bit-for-bit. ``cols`` must be > 0 (a zero-length row has no
 * mean); ``rows`` may be 0 (empty outputs). The 1-d case is rows=1,
 * cols=numel. Backward is unchanged: it reads the saved x_hat and
 * inv_std, so a bench toggling ``_C_AVAILABLE`` between forward
 * and backward still works.
 */
static PyObject *
darkcore_layer_norm_fwd(PyObject *self, PyObject *args)
{
    PyObject *x_obj;
    Py_ssize_t rows, cols;
    double eps;
    if (!PyArg_ParseTuple(args, "Onnd", &x_obj, &rows, &cols, &eps))
        return NULL;
    if (rows < 0 || cols <= 0 || eps < 0) {
        PyErr_SetString(PyExc_ValueError,
                        "rows must be >= 0, cols must be > 0 and "
                        "eps must be >= 0");
        return NULL;
    }

    Py_buffer x_buf;
    if (get_float_buffer(x_obj, &x_buf, "x") < 0) return NULL;
    if (check_len(&x_buf, rows * cols, "x") < 0) {
        PyBuffer_Release(&x_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, rows * cols * (Py_ssize_t)sizeof(float));
    PyObject *xh = PyBytes_FromStringAndSize(
        NULL, rows * cols * (Py_ssize_t)sizeof(float));
    PyObject *inv = PyBytes_FromStringAndSize(
        NULL, rows * (Py_ssize_t)sizeof(float));
    if (out == NULL || xh == NULL || inv == NULL) {
        Py_XDECREF(out);
        Py_XDECREF(xh);
        Py_XDECREF(inv);
        PyBuffer_Release(&x_buf);
        return NULL;
    }
    float *x = (float *)x_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);
    float *h = (float *)PyBytes_AS_STRING(xh);
    float *iv = (float *)PyBytes_AS_STRING(inv);

    for (Py_ssize_t r = 0; r < rows; r++) {
        const float *row = x + r * cols;
        double mean = 0.0;
        for (Py_ssize_t c = 0; c < cols; c++)
            mean += (double)row[c];
        mean /= (double)cols;
        double var = 0.0;
        for (Py_ssize_t c = 0; c < cols; c++) {
            double d = (double)row[c] - mean;
            var += d * d;
        }
        var /= (double)cols;
        double inv_std = 1.0 / sqrt(var + eps);
        iv[r] = (float)inv_std;
        for (Py_ssize_t c = 0; c < cols; c++) {
            float v = (float)(((double)row[c] - mean) * inv_std);
            o[r * cols + c] = v;
            h[r * cols + c] = v;
        }
    }

    PyBuffer_Release(&x_buf);
    PyObject *res = PyTuple_Pack(3, out, xh, inv);
    Py_DECREF(out);
    Py_DECREF(xh);
    Py_DECREF(inv);
    return res;
}

/* --- LayerNorm grad ----------------------------------------------------- */
/* layer_norm_grads(g, x_hat, inv_std, rows, cols) -> bytes
 * The one grad a LayerNorm backward needs, given the upstream grad
 * G, the saved normalised values X_HAT and the per-row inverse
 * stds INV_STD (all flat row-major, rows*cols elements; inv_std
 * has rows elements):
 *   dx = inv * (dy - mean(dy) - x_hat * mean(dy * x_hat)) per row
 * — the standard formula, the same one ``Tensor.layer_norm._bw``
 * uses. Day 25's profile made ``layer_norm._bw`` the top backward
 * sink (0.165s cumulative over 1,608 calls per tiny-LM epoch —
 * the Python mean_dy / mean_dy_xh loops). Each row's two means
 * accumulate in double in element order, with plain sequential
 * adds — the same as the explicit loops in ``Tensor.layer_norm._bw``,
 * which must NOT use ``sum()``: CPython 3.12's sum() is
 * Neumaier-compensated and differs from a naive add by 1 ulp on
 * some inputs (Day 25 fix). The per-element formula is computed in
 * double and stored as float32, so results match the Python loops
 * bit-for-bit. Zero-size inputs return empty bytes.
 */
static PyObject *
darkcore_layer_norm_grads(PyObject *self, PyObject *args)
{
    PyObject *g_obj, *xh_obj, *inv_obj;
    Py_ssize_t rows, cols;
    if (!PyArg_ParseTuple(args, "OOOnn", &g_obj, &xh_obj, &inv_obj,
                          &rows, &cols))
        return NULL;
    if (rows < 0 || cols <= 0) {
        PyErr_SetString(PyExc_ValueError,
                        "rows must be >= 0 and cols must be > 0");
        return NULL;
    }

    Py_buffer g_buf, xh_buf, inv_buf;
    if (get_float_buffer(g_obj, &g_buf, "g") < 0) return NULL;
    if (get_float_buffer(xh_obj, &xh_buf, "x_hat") < 0) {
        PyBuffer_Release(&g_buf);
        return NULL;
    }
    if (get_float_buffer(inv_obj, &inv_buf, "inv_std") < 0) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&xh_buf);
        return NULL;
    }
    if (check_len(&g_buf, rows * cols, "g") < 0 ||
        check_len(&xh_buf, rows * cols, "x_hat") < 0 ||
        check_len(&inv_buf, rows, "inv_std") < 0) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&xh_buf);
        PyBuffer_Release(&inv_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, rows * cols * (Py_ssize_t)sizeof(float));
    if (out == NULL) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&xh_buf);
        PyBuffer_Release(&inv_buf);
        return NULL;
    }
    float *g = (float *)g_buf.buf;
    float *xh = (float *)xh_buf.buf;
    float *iv = (float *)inv_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);

    for (Py_ssize_t r = 0; r < rows; r++) {
        const float *grow = g + r * cols;
        const float *xhrow = xh + r * cols;
        double mean_dy = 0.0;
        double mean_dy_xh = 0.0;
        for (Py_ssize_t c = 0; c < cols; c++) {
            mean_dy += (double)grow[c];
            mean_dy_xh += (double)grow[c] * (double)xhrow[c];
        }
        mean_dy /= (double)cols;
        mean_dy_xh /= (double)cols;
        double inv = (double)iv[r];
        for (Py_ssize_t c = 0; c < cols; c++)
            o[r * cols + c] = (float)(inv * ((double)grow[c] - mean_dy
                                             - (double)xhrow[c]
                                               * mean_dy_xh));
    }

    PyBuffer_Release(&g_buf);
    PyBuffer_Release(&xh_buf);
    PyBuffer_Release(&inv_buf);
    return out;
}

/* --- softmax grad ------------------------------------------------------- */
/* softmax_grads(g, s, rows, cols, dim) -> bytes
 * The one grad a softmax backward needs, given the upstream grad G
 * and the softmax output S (both flat row-major, rows*cols elements):
 *   grad_i = s_i * (g_i - sum_j g_j * s_j) per slice
 * — the softmax Jacobian applied to the upstream grad. ``dim`` is
 * 1 for row-wise slices (each row of length cols, contiguous) or 0
 * for column-wise slices (each column of length rows, strided by
 * cols); the 1-d case is rows=1, cols=numel, dim=1. Day 24's
 * profile made ``softmax._bw`` the #2 backward sink (0.200s
 * cumulative over 1,608 calls per tiny-LM epoch — the Jacobian
 * Python loops; only the construction went on Day 24). Each slice's
 * dot product accumulates in double in slice order, with plain
 * sequential adds — the same as the explicit loop in
 * ``Tensor.softmax._bw``, which must NOT use ``sum()``: CPython
 * 3.12's sum() is Neumaier-compensated and differs from a naive
 * add by 1 ulp, and the cancellation in ``s*(g-dot)`` amplifies
 * that into a ~6e-6 relative grad difference on peaked rows
 * (Day 25 fix). Stored as float32, so results match the Python
 * loops bit-for-bit. Zero-size inputs return empty bytes.
 */
static PyObject *
darkcore_softmax_grads(PyObject *self, PyObject *args)
{
    PyObject *g_obj, *s_obj;
    Py_ssize_t rows, cols;
    long dim;
    if (!PyArg_ParseTuple(args, "OOnnl", &g_obj, &s_obj, &rows, &cols,
                          &dim))
        return NULL;
    if (rows < 0 || cols < 0) {
        PyErr_SetString(PyExc_ValueError, "rows and cols must be >= 0");
        return NULL;
    }
    if (dim < 0 || dim > 1) {
        PyErr_SetString(PyExc_ValueError, "dim must be 0 or 1");
        return NULL;
    }

    Py_buffer g_buf, s_buf;
    if (get_float_buffer(g_obj, &g_buf, "g") < 0) return NULL;
    if (get_float_buffer(s_obj, &s_buf, "s") < 0) {
        PyBuffer_Release(&g_buf);
        return NULL;
    }
    if (check_len(&g_buf, rows * cols, "g") < 0 ||
        check_len(&s_buf, rows * cols, "s") < 0) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&s_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, rows * cols * (Py_ssize_t)sizeof(float));
    if (out == NULL) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&s_buf);
        return NULL;
    }
    float *g = (float *)g_buf.buf;
    float *s = (float *)s_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);

    if (dim == 1) {
        for (Py_ssize_t r = 0; r < rows; r++) {
            const float *gr = g + r * cols;
            const float *sr = s + r * cols;
            double dot = 0.0;
            for (Py_ssize_t c = 0; c < cols; c++)
                dot += (double)gr[c] * (double)sr[c];
            for (Py_ssize_t c = 0; c < cols; c++)
                o[r * cols + c] = (float)((double)sr[c]
                                          * ((double)gr[c] - dot));
        }
    } else {
        for (Py_ssize_t c = 0; c < cols; c++) {
            double dot = 0.0;
            for (Py_ssize_t r = 0; r < rows; r++)
                dot += (double)g[r * cols + c] * (double)s[r * cols + c];
            for (Py_ssize_t r = 0; r < rows; r++)
                o[r * cols + c] = (float)((double)s[r * cols + c]
                                          * ((double)g[r * cols + c]
                                             - dot));
        }
    }

    PyBuffer_Release(&g_buf);
    PyBuffer_Release(&s_buf);
    return out;
}

/* --- softmax forward ---------------------------------------------------- */
/* softmax_fwd(x, rows, cols, dim) -> bytes
 * The softmax forward ``Tensor.softmax`` needs, numerically stable
 * (max-subtraction per slice): out_i = exp(x_i - m) / sum_j
 * exp(x_j - m) per slice. ``dim`` is 1 for row-wise slices (each
 * row of length cols, contiguous) or 0 for column-wise slices
 * (each column of length rows, strided by cols); the 1-d case is
 * rows=1, cols=numel, dim=1. Day 25's profile made the softmax
 * forward the next cost after the grads went C (0.078s own over
 * 1,608 calls per tiny-LM epoch — the Python max/exp/sum loops).
 * Each slice's total accumulates in double in slice order, with
 * plain sequential adds — the same as the explicit loop in
 * ``Tensor.softmax``, which must NOT use ``sum()``: CPython 3.12's
 * sum() is Neumaier-compensated and differs from a naive add by
 * 1 ulp (Day 25 fix). The exps are held in a double scratch buffer
 * (one slice at a time), so each exp() is computed once; the
 * division is in double and the result stored as float32, so the
 * output matches the Python loops bit-for-bit. Zero-size inputs
 * return empty bytes.
 */
static PyObject *
darkcore_softmax_fwd(PyObject *self, PyObject *args)
{
    PyObject *x_obj;
    Py_ssize_t rows, cols;
    long dim;
    if (!PyArg_ParseTuple(args, "Onnl", &x_obj, &rows, &cols, &dim))
        return NULL;
    if (rows < 0 || cols < 0) {
        PyErr_SetString(PyExc_ValueError, "rows and cols must be >= 0");
        return NULL;
    }
    if (dim < 0 || dim > 1) {
        PyErr_SetString(PyExc_ValueError, "dim must be 0 or 1");
        return NULL;
    }

    Py_buffer x_buf;
    if (get_float_buffer(x_obj, &x_buf, "x") < 0) return NULL;
    if (check_len(&x_buf, rows * cols, "x") < 0) {
        PyBuffer_Release(&x_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, rows * cols * (Py_ssize_t)sizeof(float));
    if (out == NULL) {
        PyBuffer_Release(&x_buf);
        return NULL;
    }
    /* One slice of exps at a time: the longer of a row / a column. */
    Py_ssize_t n_slice = rows > cols ? rows : cols;
    double *exps = (double *)PyMem_Malloc(
        (n_slice > 0 ? n_slice : 1) * sizeof(double));
    if (exps == NULL) {
        Py_DECREF(out);
        PyBuffer_Release(&x_buf);
        return PyErr_NoMemory();
    }
    float *x = (float *)x_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);

    /* Zero-size inputs return empty bytes: with rows == 0 or
     * cols == 0 there is no slice to take a max of, so the loops
     * below must not run (row[0] / x[c] would read out of bounds). */
    if (rows > 0 && cols > 0) {
    if (dim == 1) {
        for (Py_ssize_t r = 0; r < rows; r++) {
            const float *row = x + r * cols;
            double m = (double)row[0];
            for (Py_ssize_t c = 1; c < cols; c++)
                if ((double)row[c] > m)
                    m = (double)row[c];
            double total = 0.0;
            for (Py_ssize_t c = 0; c < cols; c++) {
                exps[c] = exp((double)row[c] - m);
                total += exps[c];
            }
            for (Py_ssize_t c = 0; c < cols; c++)
                o[r * cols + c] = (float)(exps[c] / total);
        }
    } else {
        for (Py_ssize_t c = 0; c < cols; c++) {
            double m = (double)x[c];
            for (Py_ssize_t r = 1; r < rows; r++)
                if ((double)x[r * cols + c] > m)
                    m = (double)x[r * cols + c];
            double total = 0.0;
            for (Py_ssize_t r = 0; r < rows; r++) {
                exps[r] = exp((double)x[r * cols + c] - m);
                total += exps[r];
            }
            for (Py_ssize_t r = 0; r < rows; r++)
                o[r * cols + c] = (float)(exps[r] / total);
        }
    }
    }

    PyMem_Free(exps);
    PyBuffer_Release(&x_buf);
    return out;
}

/* --- narrow grad -------------------------------------------------------- */
/* narrow_grad(g, rows, cols, dim, start, length) -> bytes
 * The grad scatter a ``Tensor.narrow`` backward needs: a zeroed
 * (rows, cols) float32 buffer with the upstream grad G scattered
 * into the sliced block, zeros elsewhere. ``dim`` is 0 for a
 * row block (rows ``start..start+length`` of G, one row per row)
 * or 1 for a column block (columns ``start..start+length`` of
 * each row of G); the 1-d case is rows=1, cols=numel, dim=1.
 * Day 24's profile made ``narrow._bw2`` the backward phase's top
 * sink (0.214s cumulative over 6,432 calls per tiny-LM epoch —
 * the scatter loops remain after Day 22 moved the construction
 * to ``_from_raw``). The output is zeroed with memset (the
 * ``PyBytes_FromStringAndSize`` buffer is uninitialised) and
 * fully overwritten inside the block. Each element is a plain
 * float32 copy — no arithmetic, so the result is bit-identical
 * to the Python scatter. The block must fit (start+length <=
 * rows for dim 0, <= cols for dim 1); the caller only calls
 * this with a block a successful forward built.
 */
static PyObject *
darkcore_narrow_grad(PyObject *self, PyObject *args)
{
    PyObject *g_obj;
    Py_ssize_t rows, cols, start, length;
    long dim;
    if (!PyArg_ParseTuple(args, "Onnlnn", &g_obj, &rows, &cols, &dim,
                          &start, &length))
        return NULL;
    if (rows < 0 || cols < 0 || start < 0 || length < 0) {
        PyErr_SetString(PyExc_ValueError,
                        "rows, cols, start and length must be >= 0");
        return NULL;
    }
    if (dim < 0 || dim > 1) {
        PyErr_SetString(PyExc_ValueError, "dim must be 0 or 1");
        return NULL;
    }
    if ((dim == 0 && start + length > rows) ||
        (dim == 1 && start + length > cols)) {
        PyErr_SetString(PyExc_ValueError,
                        "narrow block does not fit the parent shape");
        return NULL;
    }

    Py_buffer g_buf;
    if (get_float_buffer(g_obj, &g_buf, "g") < 0) return NULL;
    Py_ssize_t need = (dim == 0) ? length * cols : rows * length;
    if (check_len(&g_buf, need, "g") < 0) {
        PyBuffer_Release(&g_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, rows * cols * (Py_ssize_t)sizeof(float));
    if (out == NULL) {
        PyBuffer_Release(&g_buf);
        return NULL;
    }
    float *g = (float *)g_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);
    memset(o, 0, (size_t)(rows * cols * sizeof(float)));

    if (dim == 0) {
        for (Py_ssize_t r = 0; r < length; r++)
            for (Py_ssize_t c = 0; c < cols; c++)
                o[(start + r) * cols + c] = g[r * cols + c];
    } else {
        for (Py_ssize_t r = 0; r < rows; r++)
            for (Py_ssize_t c = 0; c < length; c++)
                o[r * cols + start + c] = g[r * length + c];
    }

    PyBuffer_Release(&g_buf);
    return out;
}

/* --- narrow scatter, in place ----------------------------------------- */
/* narrow_scatter_into(dst, g, rows, cols, dim, start, length) -> None
 * The Day 28 version of ``narrow_grad``: instead of allocating a
 * bytes object and returning it (the caller then pays an
 * ``array.frombytes`` copy — the Day 27 profile put the
 * ``narrow_grad_c`` wrapper's own time at 0.050s over 6,432 calls
 * per epoch, and the isolated probe measured the wrapper 0.4–1.1
 * us/call over the raw C call), it writes into ``dst`` — a writable
 * float32 buffer of ``rows * cols`` the caller owns. ``dst`` is
 * zeroed here first (a C memset), then ``g`` is scattered into the
 * sliced block, exactly the ``narrow_grad`` loops. Same plain
 * float32 copies, so the result is bit-identical to
 * ``narrow_grad`` and to the Python scatter. The block must fit
 * (start+length <= rows for dim 0, <= cols for dim 1); ``dst``
 * must hold rows*cols float32 elements.
 */
static PyObject *
darkcore_narrow_scatter_into(PyObject *self, PyObject *args)
{
    PyObject *dst_obj, *g_obj;
    Py_ssize_t rows, cols, start, length;
    long dim;
    if (!PyArg_ParseTuple(args, "OOnnlnn", &dst_obj, &g_obj, &rows,
                          &cols, &dim, &start, &length))
        return NULL;
    if (rows < 0 || cols < 0 || start < 0 || length < 0) {
        PyErr_SetString(PyExc_ValueError,
                        "rows, cols, start and length must be >= 0");
        return NULL;
    }
    if (dim < 0 || dim > 1) {
        PyErr_SetString(PyExc_ValueError, "dim must be 0 or 1");
        return NULL;
    }
    if ((dim == 0 && start + length > rows) ||
        (dim == 1 && start + length > cols)) {
        PyErr_SetString(PyExc_ValueError,
                        "narrow block does not fit the parent shape");
        return NULL;
    }

    Py_buffer dst_buf, g_buf;
    if (PyObject_GetBuffer(dst_obj, &dst_buf, PyBUF_WRITABLE) < 0)
        return NULL;
    if (get_float_buffer(g_obj, &g_buf, "g") < 0) {
        PyBuffer_Release(&dst_buf);
        return NULL;
    }
    Py_ssize_t need = (dim == 0) ? length * cols : rows * length;
    if (check_len(&g_buf, need, "g") < 0 ||
        check_len(&dst_buf, rows * cols, "dst") < 0) {
        PyBuffer_Release(&dst_buf);
        PyBuffer_Release(&g_buf);
        return NULL;
    }

    float *g = (float *)g_buf.buf;
    float *o = (float *)dst_buf.buf;
    memset(o, 0, (size_t)(rows * cols * sizeof(float)));

    if (dim == 0) {
        for (Py_ssize_t r = 0; r < length; r++)
            for (Py_ssize_t c = 0; c < cols; c++)
                o[(start + r) * cols + c] = g[r * cols + c];
    } else {
        for (Py_ssize_t r = 0; r < rows; r++)
            for (Py_ssize_t c = 0; c < length; c++)
                o[r * cols + start + c] = g[r * length + c];
    }

    PyBuffer_Release(&dst_buf);
    PyBuffer_Release(&g_buf);
    Py_RETURN_NONE;
}

/* --- narrow forward --------------------------------------------------- */
/* narrow_fwd(x, rows, cols, dim, start, length) -> bytes
 * The block a ``Tensor.narrow`` forward slices out: rows
 * ``start..start+length`` for ``dim`` 0, columns
 * ``start..start+length`` of each row for ``dim`` 1; the 1-d case
 * is rows=1, cols=numel, dim=1. Day 26's forward profile made
 * ``narrow`` the forward phase's top sink (0.376s cumulative over
 * 6,432 calls per tiny-LM epoch — the list-comp copy); its
 * backward got the C scatter on Day 25, the forward is the same
 * plain float32 copy in the other direction, bit-identical to
 * the Python loops. The block must fit the parent shape.
 */
static PyObject *
darkcore_narrow_fwd(PyObject *self, PyObject *args)
{
    PyObject *x_obj;
    Py_ssize_t rows, cols, start, length;
    long dim;
    if (!PyArg_ParseTuple(args, "Onnlnn", &x_obj, &rows, &cols, &dim,
                          &start, &length))
        return NULL;
    if (rows < 0 || cols < 0 || start < 0 || length < 0) {
        PyErr_SetString(PyExc_ValueError,
                        "rows, cols, start and length must be >= 0");
        return NULL;
    }
    if (dim < 0 || dim > 1) {
        PyErr_SetString(PyExc_ValueError, "dim must be 0 or 1");
        return NULL;
    }
    if ((dim == 0 && start + length > rows) ||
        (dim == 1 && start + length > cols)) {
        PyErr_SetString(PyExc_ValueError,
                        "narrow block does not fit the parent shape");
        return NULL;
    }

    Py_buffer x_buf;
    if (get_float_buffer(x_obj, &x_buf, "x") < 0) return NULL;
    if (check_len(&x_buf, rows * cols, "x") < 0) {
        PyBuffer_Release(&x_buf);
        return NULL;
    }
    Py_ssize_t out_n = (dim == 0) ? length * cols : rows * length;
    PyObject *out = PyBytes_FromStringAndSize(
        NULL, out_n * (Py_ssize_t)sizeof(float));
    if (out == NULL) {
        PyBuffer_Release(&x_buf);
        return NULL;
    }
    const float *x = (const float *)x_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);
    if (dim == 0) {
        memcpy(o, x + start * cols,
               (size_t)(length * cols * (Py_ssize_t)sizeof(float)));
    } else {
        for (Py_ssize_t r = 0; r < rows; r++)
            memcpy(o + r * length, x + r * cols + start,
                   (size_t)(length * (Py_ssize_t)sizeof(float)));
    }
    PyBuffer_Release(&x_buf);
    return out;
}

/* --- tanh forward ------------------------------------------------------- */
/* tanh_fwd(x, n) -> bytes
 * Elementwise tanh in one call: out[i] = tanh(x[i]), computed in
 * double and stored as float32 — the same rounding as the Python
 * ``math.tanh`` list comp in ``CoreTensor.tanh``. Day 24's tape
 * profile made tanh the biggest remaining Python backward branch
 * in a tape TransformerBlock step (0.143 ms in isolation) and its
 * forward is the same Python loop — the GELU record is built from
 * it, so the forward is what this kernel removes. Zero-size
 * inputs return empty bytes. Needs libm (tanh); build_c.py links
 * -lm.
 */
static PyObject *
darkcore_tanh_fwd(PyObject *self, PyObject *args)
{
    PyObject *x_obj;
    Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "On", &x_obj, &n))
        return NULL;
    if (n < 0) {
        PyErr_SetString(PyExc_ValueError, "n must be >= 0");
        return NULL;
    }

    Py_buffer x_buf;
    if (get_float_buffer(x_obj, &x_buf, "x") < 0) return NULL;
    if (check_len(&x_buf, n, "x") < 0) {
        PyBuffer_Release(&x_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, n * (Py_ssize_t)sizeof(float));
    if (out == NULL) {
        PyBuffer_Release(&x_buf);
        return NULL;
    }
    float *x = (float *)x_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);

    for (Py_ssize_t i = 0; i < n; i++)
        o[i] = (float)tanh((double)x[i]);

    PyBuffer_Release(&x_buf);
    return out;
}

/* --- tanh grad ---------------------------------------------------------- */
/* tanh_grads(g, out, n) -> bytes
 * The one grad a tanh backward needs, given the upstream grad G
 * and the tanh output OUT (both flat row-major, n elements):
 *   grad_i = g_i * (1 - out_i^2)
 * — the derivative read from the live output (immutable during
 * backward). Day 25's profile made the tape's tanh backward the
 * biggest remaining Python branch (0.108 ms in isolation, 4.3%
 * of a 2.51 ms tape step). Each element is computed in double
 * and stored as float32 — the same rounding as the Python loop
 * in ``Tape.backward``'s OP_TANH branch, so results match it
 * bit-for-bit. Zero-size inputs return empty bytes.
 */
static PyObject *
darkcore_tanh_grads(PyObject *self, PyObject *args)
{
    PyObject *g_obj, *out_obj;
    Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "OOn", &g_obj, &out_obj, &n))
        return NULL;
    if (n < 0) {
        PyErr_SetString(PyExc_ValueError, "n must be >= 0");
        return NULL;
    }

    Py_buffer g_buf, out_buf;
    if (get_float_buffer(g_obj, &g_buf, "g") < 0) return NULL;
    if (get_float_buffer(out_obj, &out_buf, "out") < 0) {
        PyBuffer_Release(&g_buf);
        return NULL;
    }
    if (check_len(&g_buf, n, "g") < 0 ||
        check_len(&out_buf, n, "out") < 0) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&out_buf);
        return NULL;
    }

    PyObject *res = PyBytes_FromStringAndSize(
        NULL, n * (Py_ssize_t)sizeof(float));
    if (res == NULL) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&out_buf);
        return NULL;
    }
    float *g = (float *)g_buf.buf;
    float *s = (float *)out_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(res);

    for (Py_ssize_t i = 0; i < n; i++) {
        double si = (double)s[i];
        o[i] = (float)((double)g[i] * (1.0 - si * si));
    }

    PyBuffer_Release(&g_buf);
    PyBuffer_Release(&out_buf);
    return res;
}

/* --- unary elementwise forward ------------------------------------------ */
/* unary_fwd(x, n, op) -> bytes
 * One elementwise unary op in one call, op: 0=exp, 1=log, 2=neg,
 * 3=tanh. The last Python list-comps in the tiny-LM epoch's
 * forward: CrossEntropyLoss's ``shifted.exp()`` and ``log_sum``
 * (``exp_row.sum().log()``), BCELoss's ``p.log()`` and its
 * ``-(...)``, and ``nn.Tanh``'s ``x.tanh()`` — Day 29's
 * profile_forward_machinery counted exp/log/neg at 402 calls
 * each per epoch (tanh is fused away by Tensor.gelu in the epoch
 * but is still a public op). Each element is computed in double
 * and stored as float32 — the same rounding as the Python list
 * comps in ``Tensor.exp`` / ``log`` / ``__neg__`` / ``tanh``.
 * Error behaviour matches the Python path exactly, so the C
 * kernel can replace it with no behaviour change: log raises
 * ValueError ("math domain error") for x <= 0, as ``math.log``
 * does; exp raises OverflowError ("math range error") only when
 * ``math.exp`` itself overflows the double (x > ~709.78) — for
 * x in (88.7, 709.78] the double result is finite but above
 * float32 range, and ``array('f', ...)`` saturates it to inf
 * instead of raising, so the kernel stores INFINITY there too
 * (an explicit check, not a float cast of an out-of-range
 * double). tanh and neg cannot fail. Zero-size inputs return
 * empty bytes.
 * Needs libm (exp/log/tanh); build_c.py links -lm.
 */
static PyObject *
darkcore_unary_fwd(PyObject *self, PyObject *args)
{
    PyObject *x_obj;
    Py_ssize_t n;
    long op;
    if (!PyArg_ParseTuple(args, "Onl", &x_obj, &n, &op))
        return NULL;
    if (n < 0) {
        PyErr_SetString(PyExc_ValueError, "n must be >= 0");
        return NULL;
    }
    if (op < 0 || op > 3) {
        PyErr_SetString(PyExc_ValueError,
                        "unary op must be 0 (exp), 1 (log), 2 (neg) or 3 (tanh)");
        return NULL;
    }

    Py_buffer x_buf;
    if (get_float_buffer(x_obj, &x_buf, "x") < 0) return NULL;
    if (check_len(&x_buf, n, "x") < 0) {
        PyBuffer_Release(&x_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, n * (Py_ssize_t)sizeof(float));
    if (out == NULL) {
        PyBuffer_Release(&x_buf);
        return NULL;
    }
    float *x = (float *)x_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);

    for (Py_ssize_t i = 0; i < n; i++) {
        double xv = (double)x[i];
        double r;
        if (op == 0) {
            r = exp(xv);
            if (isinf(r)) {
                /* math.exp raises OverflowError here (x > ~709);
                 * free the output first, like the log branch. */
                Py_DECREF(out);
                PyBuffer_Release(&x_buf);
                PyErr_SetString(PyExc_OverflowError, "math range error");
                return NULL;
            }
            /* Finite but above float32 range: array('f', ...)
             * saturates to inf (it does not raise), so store
             * INFINITY explicitly rather than casting an
             * out-of-range double to float. */
            o[i] = (r > (double)FLT_MAX) ? (float)INFINITY : (float)r;
            continue;
        } else if (op == 1) {
            if (xv <= 0.0) {
                Py_DECREF(out);
                PyBuffer_Release(&x_buf);
                PyErr_SetString(PyExc_ValueError, "math domain error");
                return NULL;
            }
            r = log(xv);
        } else if (op == 2) {
            r = -xv;
        } else {
            r = tanh(xv);
        }
        o[i] = (float)r;
    }

    PyBuffer_Release(&x_buf);
    return out;
}

/* --- unary elementwise grad --------------------------------------------- */
/* unary_grads(g, v, n, op) -> bytes
 * The one grad a unary backward needs, given the upstream grad G
 * and the saved INPUT V (both flat row-major, n elements), op:
 * 0=exp (grad = g * exp(x)), 1=log (grad = g / x), 2=neg (v is
 * ignored, the caller passes g itself: grad = -g), 3=tanh
 * (grad = g * (1 - tanh(x)^2)). The grad is recomputed from the
 * input on purpose: the old Python ``_bw`` closures closed over
 * the forward's float64 list (``math.exp`` / ``math.tanh`` in
 * double), and reading the stored float32 output instead moves
 * the grad by 1 ulp — which moved train_tiny_lm's trajectory
 * (12 epochs / 0.4000 -> 11 / 0.5588) when this kernel first
 * read the output. Recomputing from the input gives exactly the
 * old values (same libm call on the same float32 input, in
 * double, stored as float32), so the Day 25 trajectory standard
 * holds. Each element is computed in double and stored as
 * float32 — the same rounding as the Python loops in
 * ``Tensor.exp`` / ``log`` / ``__neg__`` / ``tanh``'s ``_bw``,
 * so C and Python agree bit-for-bit. For op 1 the caller
 * guarantees v > 0 (the forward already raised for x <= 0), so
 * no division-by-zero check is needed here. Zero-size inputs
 * return empty bytes.
 */
static PyObject *
darkcore_unary_grads(PyObject *self, PyObject *args)
{
    PyObject *g_obj, *v_obj;
    Py_ssize_t n;
    long op;
    if (!PyArg_ParseTuple(args, "OOnl", &g_obj, &v_obj, &n, &op))
        return NULL;
    if (n < 0) {
        PyErr_SetString(PyExc_ValueError, "n must be >= 0");
        return NULL;
    }
    if (op < 0 || op > 3) {
        PyErr_SetString(PyExc_ValueError,
                        "unary grad op must be 0 (exp), 1 (log), 2 (neg) or 3 (tanh)");
        return NULL;
    }

    Py_buffer g_buf, v_buf;
    if (get_float_buffer(g_obj, &g_buf, "g") < 0) return NULL;
    if (get_float_buffer(v_obj, &v_buf, "v") < 0) {
        PyBuffer_Release(&g_buf);
        return NULL;
    }
    if (check_len(&g_buf, n, "g") < 0 ||
        check_len(&v_buf, n, "v") < 0) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&v_buf);
        return NULL;
    }

    PyObject *res = PyBytes_FromStringAndSize(
        NULL, n * (Py_ssize_t)sizeof(float));
    if (res == NULL) {
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&v_buf);
        return NULL;
    }
    float *g = (float *)g_buf.buf;
    float *v = (float *)v_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(res);

    for (Py_ssize_t i = 0; i < n; i++) {
        double gv = (double)g[i];
        double vv = (double)v[i];
        double r;
        if (op == 0) {
            r = gv * exp(vv);
        } else if (op == 1) {
            r = gv / vv;
        } else if (op == 2) {
            r = -gv;
        } else {
            double tv = tanh(vv);
            r = gv * (1.0 - tv * tv);
        }
        o[i] = (float)r;
    }

    PyBuffer_Release(&g_buf);
    PyBuffer_Release(&v_buf);
    return res;
}

/* --- row reduction ------------------------------------------------------ */
/* reduce_rows(g, rows, cols) -> bytes
 * Column sums of a (rows, cols) float32 grad: out[c] = sum_r g[r*cols+c].
 * The (m, n) -> (n,) broadcast reduction ``Tensor._reduce_grad`` does
 * for a bias grad — Day 21's profile made it the cost inside
 * ``_reduce_grad`` (0.339s of 29,244 calls per tiny-LM epoch, 8,442
 * row-reductions, dominant shape (8, 16)). Each column sum accumulates
 * in double in row order — the same order as the Python loop
 * (``summed[c] += float(g[r*cols+c])``) — stored as float32, so results
 * match the Python loop to float32 rounding. Zero-size inputs return
 * empty bytes.
 */
static PyObject *
darkcore_reduce_rows(PyObject *self, PyObject *args)
{
    PyObject *g_obj;
    Py_ssize_t rows, cols;
    if (!PyArg_ParseTuple(args, "Onn", &g_obj, &rows, &cols))
        return NULL;
    if (rows < 0 || cols < 0) {
        PyErr_SetString(PyExc_ValueError, "rows and cols must be >= 0");
        return NULL;
    }

    Py_buffer g_buf;
    if (get_float_buffer(g_obj, &g_buf, "g") < 0) return NULL;
    if (check_len(&g_buf, rows * cols, "g") < 0) {
        PyBuffer_Release(&g_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, cols * (Py_ssize_t)sizeof(float));
    if (out == NULL) {
        PyBuffer_Release(&g_buf);
        return NULL;
    }
    float *g = (float *)g_buf.buf;
    float *s = (float *)PyBytes_AS_STRING(out);

    for (Py_ssize_t c = 0; c < cols; c++) {
        double acc = 0.0;
        for (Py_ssize_t r = 0; r < rows; r++)
            acc += (double)g[r * cols + c];
        s[c] = (float)acc;
    }

    PyBuffer_Release(&g_buf);
    return out;
}

/* --- broadcast elementwise op ----------------------------------------- */
/* broadcast_op(a, b, rows, cols, op) -> bytes
 * out[i] = a[i] OP b[i % cols] for i in [0, rows*cols): ``a`` is flat
 * row-major (rows*cols elements), ``b`` is one row (cols elements)
 * broadcast down the rows. op: 0=add, 1=sub, 2=mul. rows=1, cols=n
 * is the same-shape case (``b`` holds n elements); rows=m, cols=n
 * is the (m, n) + (n,) bias-add case. The one kernel
 * ``Tensor.__add__`` / ``__sub__`` / ``__mul__`` use for their
 * forward — Day 22's profile made ``_broadcast_add`` the forward
 * phase's top sink (0.554s own over 16,029 calls per tiny-LM
 * epoch): the row-expansion list comp plus the zip list comp.
 * Division is deliberately not an op: Python float division by
 * zero raises ZeroDivisionError, C would return inf, so ``div``
 * keeps its Python path. Each element is computed in double and
 * stored as float32 — the same rounding as the Python list comps,
 * so results match them to float32 rounding. Zero-size inputs
 * return empty bytes.
 */
static PyObject *
darkcore_broadcast_op(PyObject *self, PyObject *args)
{
    PyObject *a_obj, *b_obj;
    Py_ssize_t rows, cols;
    long op;
    if (!PyArg_ParseTuple(args, "OOnnl", &a_obj, &b_obj, &rows, &cols,
                          &op))
        return NULL;
    if (rows < 0 || cols < 0) {
        PyErr_SetString(PyExc_ValueError, "rows and cols must be >= 0");
        return NULL;
    }
    if (op < 0 || op > 2) {
        PyErr_SetString(PyExc_ValueError, "op must be 0 (add), 1 (sub) "
                        "or 2 (mul)");
        return NULL;
    }

    Py_buffer a_buf, b_buf;
    if (get_float_buffer(a_obj, &a_buf, "a") < 0) return NULL;
    if (get_float_buffer(b_obj, &b_buf, "b") < 0) {
        PyBuffer_Release(&a_buf);
        return NULL;
    }
    if (check_len(&a_buf, rows * cols, "a") < 0 ||
        check_len(&b_buf, cols, "b") < 0) {
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, rows * cols * (Py_ssize_t)sizeof(float));
    if (out == NULL) {
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }
    float *a = (float *)a_buf.buf;
    float *b = (float *)b_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);

    for (Py_ssize_t i = 0; i < rows * cols; i++) {
        double bv = (double)b[i % cols];
        double av = (double)a[i];
        if (op == 0)
            o[i] = (float)(av + bv);
        else if (op == 1)
            o[i] = (float)(av - bv);
        else
            o[i] = (float)(av * bv);
    }

    PyBuffer_Release(&a_buf);
    PyBuffer_Release(&b_buf);
    return out;
}

/* --- scalar grad -------------------------------------------------------- */
/* scalar_grad(g, s, n, op) -> bytes
 * The one grad a scalar elementwise backward needs: op 0 is
 * ``g * s`` (the ``mul_scalar`` backward), op 1 is ``g / s`` (the
 * ``div_scalar`` backward). Day 22's profile made the scalar-mul
 * ``_bw`` the backward phase's top sink (0.191s own over 4,020
 * calls per tiny-LM epoch — the ``[float(gv) * s for gv in ...]``
 * list comp). Each element is computed in double and stored as
 * float32 — the same rounding as the Python list comps. Division
 * by zero is NOT handled here: the caller only uses op 1 when
 * ``s != 0.0`` (Python float division by zero raises
 * ZeroDivisionError, C would return inf — the op keeps its Python
 * path for s == 0.0). Zero-size inputs return empty bytes.
 */
static PyObject *
darkcore_scalar_grad(PyObject *self, PyObject *args)
{
    PyObject *g_obj;
    double s;
    Py_ssize_t n;
    long op;
    if (!PyArg_ParseTuple(args, "Odnl", &g_obj, &s, &n, &op))
        return NULL;
    if (n < 0) {
        PyErr_SetString(PyExc_ValueError, "n must be >= 0");
        return NULL;
    }
    if (op < 0 || op > 1) {
        PyErr_SetString(PyExc_ValueError, "op must be 0 (mul) or 1 (div)");
        return NULL;
    }

    Py_buffer g_buf;
    if (get_float_buffer(g_obj, &g_buf, "g") < 0) return NULL;
    if (check_len(&g_buf, n, "g") < 0) {
        PyBuffer_Release(&g_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, n * (Py_ssize_t)sizeof(float));
    if (out == NULL) {
        PyBuffer_Release(&g_buf);
        return NULL;
    }
    float *g = (float *)g_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);

    if (op == 0) {
        for (Py_ssize_t i = 0; i < n; i++)
            o[i] = (float)((double)g[i] * s);
    } else {
        for (Py_ssize_t i = 0; i < n; i++)
            o[i] = (float)((double)g[i] / s);
    }

    PyBuffer_Release(&g_buf);
    return out;
}

/* --- scalar forward --------------------------------------------------- */
/* scalar_op(x, s, n, op) -> bytes
 * Elementwise scalar forward: out[i] = x[i] OP s, op 0=add, 1=sub,
 * 2=mul. ``s`` is a double, NOT rounded to float32 first: Tensor's
 * Python list comps work on the full float64 scalar (e.g. SDPA's
 * 1/sqrt(8) = 0.3535533905932738), and rounding s to float32 first —
 * what the Day 28 broadcast_op reuse did (array("f", [s])) — differs
 * by 1 ulp (found by the Day 28 train_tiny_lm probe: epoch 1 moved
 * 10.1170 -> 10.1171 and the stopping epoch 12 -> 17). Each element
 * is computed in double and stored as float32 — the same rounding
 * as the Python list comps, so the forward is bit-identical across
 * the toggle. Division is not an op here (Python float division by
 * zero raises ZeroDivisionError, C would return inf) — ``div``
 * keeps its Python path. Zero-size inputs return empty bytes.
 */
static PyObject *
darkcore_scalar_op(PyObject *self, PyObject *args)
{
    PyObject *x_obj;
    double s;
    Py_ssize_t n;
    long op;
    if (!PyArg_ParseTuple(args, "Odnl", &x_obj, &s, &n, &op))
        return NULL;
    if (n < 0) {
        PyErr_SetString(PyExc_ValueError, "n must be >= 0");
        return NULL;
    }
    if (op < 0 || op > 2) {
        PyErr_SetString(PyExc_ValueError,
                        "op must be 0 (add), 1 (sub) or 2 (mul)");
        return NULL;
    }

    Py_buffer x_buf;
    if (get_float_buffer(x_obj, &x_buf, "x") < 0) return NULL;
    if (check_len(&x_buf, n, "x") < 0) {
        PyBuffer_Release(&x_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, n * (Py_ssize_t)sizeof(float));
    if (out == NULL) {
        PyBuffer_Release(&x_buf);
        return NULL;
    }
    float *x = (float *)x_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);

    if (op == 0) {
        for (Py_ssize_t i = 0; i < n; i++)
            o[i] = (float)((double)x[i] + s);
    } else if (op == 1) {
        for (Py_ssize_t i = 0; i < n; i++)
            o[i] = (float)((double)x[i] - s);
    } else {
        for (Py_ssize_t i = 0; i < n; i++)
            o[i] = (float)((double)x[i] * s);
    }

    PyBuffer_Release(&x_buf);
    return out;
}

/* --- in-place accumulation -------------------------------------------- */
/* accum(dst, src) -> None
 * In-place ``dst[i] += src[i]`` over len(dst) float32 elements.
 * ``dst`` is the stored grad (writable buffer), ``src`` the new
 * grad (readable buffer); both must hold the same number of
 * float32 elements. The C path for the ``+=`` loop in
 * ``Tensor._accum`` and ``Tape._accum`` — Day 18's profile made
 * that loop the second cProfile sink of a tiny-LM epoch
 * (``_accum`` 1.40s own over 67,887 calls). Each add is computed
 * in double and stored as float32 — the same rounding as the
 * Python ``arr[i] += x`` (float32 read, double add, float32
 * store), so results match the Python loop bit-for-bit.
 */
static PyObject *
darkcore_accum(PyObject *self, PyObject *args)
{
    PyObject *dst_obj, *src_obj;
    if (!PyArg_ParseTuple(args, "OO", &dst_obj, &src_obj))
        return NULL;

    Py_buffer dst_buf, src_buf;
    if (PyObject_GetBuffer(dst_obj, &dst_buf, PyBUF_WRITABLE) < 0)
        return NULL;
    if (get_float_buffer(src_obj, &src_buf, "src") < 0) {
        PyBuffer_Release(&dst_buf);
        return NULL;
    }
    if (dst_buf.len != src_buf.len || dst_buf.len % 4 != 0) {
        PyErr_SetString(PyExc_ValueError,
                        "dst and src must hold the same number of "
                        "float32 elements");
        PyBuffer_Release(&dst_buf);
        PyBuffer_Release(&src_buf);
        return NULL;
    }

    float *dst = (float *)dst_buf.buf;
    float *src = (float *)src_buf.buf;
    Py_ssize_t n = dst_buf.len / (Py_ssize_t)sizeof(float);
    for (Py_ssize_t i = 0; i < n; i++)
        dst[i] = (float)((double)dst[i] + (double)src[i]);

    PyBuffer_Release(&dst_buf);
    PyBuffer_Release(&src_buf);
    Py_RETURN_NONE;
}

/* --- fused linear + relu ---------------------------------------------- */
/* fused_linear_relu(x, w, b, batch, in_f, out_f) -> (out_bytes, mask_bytes)
 * x: (batch, in_f), w: (out_f, in_f), b: (out_f,).
 * out: (batch, out_f) float32 bytes; mask: (batch*out_f) bytes, 1 where
 * the pre-ReLU value was > 0. One pass over x/W, no intermediates.
 */
static PyObject *
darkcore_fused_linear_relu(PyObject *self, PyObject *args)
{
    PyObject *x_obj, *w_obj, *b_obj;
    Py_ssize_t batch, in_f, out_f;
    if (!PyArg_ParseTuple(args, "OOOnnn", &x_obj, &w_obj, &b_obj,
                          &batch, &in_f, &out_f))
        return NULL;
    if (batch < 0 || in_f < 0 || out_f < 0) {
        PyErr_SetString(PyExc_ValueError, "batch, in_f, out_f must be >= 0");
        return NULL;
    }

    Py_buffer x_buf, w_buf, b_buf;
    if (get_float_buffer(x_obj, &x_buf, "x") < 0) return NULL;
    if (get_float_buffer(w_obj, &w_buf, "w") < 0) {
        PyBuffer_Release(&x_buf);
        return NULL;
    }
    if (get_float_buffer(b_obj, &b_buf, "b") < 0) {
        PyBuffer_Release(&x_buf);
        PyBuffer_Release(&w_buf);
        return NULL;
    }
    if (check_len(&x_buf, batch * in_f, "x") < 0 ||
        check_len(&w_buf, out_f * in_f, "w") < 0 ||
        check_len(&b_buf, out_f, "b") < 0) {
        PyBuffer_Release(&x_buf);
        PyBuffer_Release(&w_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }

    PyObject *out = PyBytes_FromStringAndSize(
        NULL, batch * out_f * (Py_ssize_t)sizeof(float));
    PyObject *mask = PyBytes_FromStringAndSize(NULL, batch * out_f);
    if (out == NULL || mask == NULL) {
        Py_XDECREF(out);
        Py_XDECREF(mask);
        PyBuffer_Release(&x_buf);
        PyBuffer_Release(&w_buf);
        PyBuffer_Release(&b_buf);
        return NULL;
    }
    float *x = (float *)x_buf.buf;
    float *w = (float *)w_buf.buf;
    float *b = (float *)b_buf.buf;
    float *o = (float *)PyBytes_AS_STRING(out);
    unsigned char *mk = (unsigned char *)PyBytes_AS_STRING(mask);
    memset(o, 0, (size_t)(batch * out_f * sizeof(float)));

    for (Py_ssize_t i = 0; i < batch; i++) {
        float *o_row = o + i * out_f;
        const float *x_row = x + i * in_f;
        for (Py_ssize_t k2 = 0; k2 < in_f; k2++) {
            float xv = x_row[k2];
            for (Py_ssize_t j = 0; j < out_f; j++)
                o_row[j] += xv * w[j * in_f + k2];
        }
    }
    for (Py_ssize_t i = 0; i < batch * out_f; i++) {
        float v = o[i] + b[i % out_f];
        if (v > 0.0f) {
            o[i] = v;
            mk[i] = 1;
        } else {
            o[i] = 0.0f;
            mk[i] = 0;
        }
    }

    PyBuffer_Release(&x_buf);
    PyBuffer_Release(&w_buf);
    PyBuffer_Release(&b_buf);
    PyObject *res = PyTuple_Pack(2, out, mask);
    Py_DECREF(out);
    Py_DECREF(mask);
    return res;
}

/* --- Adam step -------------------------------------------------------- */
/* adam_step(p, g, m, v, lr, b1, b2, bc1, bc2, eps, wd, decoupled) -> None
 * p: writable float32 buffer (params, updated in place).
 * g: readable float32 buffer (grads, same length as p).
 * m, v: writable float64 buffers (first/second moments, same length).
 * Day 27's profile: clip+step (0.65s, 35.7% of the tiny-LM epoch)
 * is bigger than backward now, and inside it the Adam Python loop
 * is ~70% (probe: Adam 0.446s vs clip 0.080s vs zero_grad ~0 over
 * 51 steps on the epoch's param shapes); zero_grad is free. One C
 * pass per param, same evaluation order as optim.Adam / AdamW:
 *   coupled (Adam):    gi = g[i] + wd*p[i]      (wd in the grad)
 *   decoupled (AdamW): p[i] -= lr*wd*p[i] first, stored float32,
 *                      then gi = g[i]
 *   m[i] = b1*m[i] + (1-b1)*gi;  v[i] = b2*v[i] + (1-b2)*gi*gi
 *   p[i] -= lr * (m[i]/bc1) / (sqrt(v[i]/bc2) + eps)
 * m/v stay float64 (array('d') on the Python side — the same
 * doubles the old list state held), so the state and the float32
 * params are bit-identical to the Python loop. No -march flags are
 * used, so no FMA contraction can change the rounding.
 */
static PyObject *
darkcore_adam_step(PyObject *self, PyObject *args)
{
    PyObject *p_obj, *g_obj, *m_obj, *v_obj;
    double lr, b1, b2, bc1, bc2, eps, wd;
    long decoupled;
    if (!PyArg_ParseTuple(args, "OOOOdddddddl", &p_obj, &g_obj,
                          &m_obj, &v_obj, &lr, &b1, &b2, &bc1, &bc2,
                          &eps, &wd, &decoupled))
        return NULL;

    Py_buffer p_buf, g_buf, m_buf, v_buf;
    if (PyObject_GetBuffer(p_obj, &p_buf, PyBUF_WRITABLE) < 0)
        return NULL;
    if (PyObject_GetBuffer(g_obj, &g_buf, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&p_buf);
        return NULL;
    }
    if (PyObject_GetBuffer(m_obj, &m_buf, PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&p_buf);
        PyBuffer_Release(&g_buf);
        return NULL;
    }
    if (PyObject_GetBuffer(v_obj, &v_buf, PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&p_buf);
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&m_buf);
        return NULL;
    }
    Py_ssize_t n = p_buf.len / (Py_ssize_t)sizeof(float);
    if (p_buf.len % (Py_ssize_t)sizeof(float) != 0 ||
        g_buf.len < n * (Py_ssize_t)sizeof(float) ||
        m_buf.len < n * (Py_ssize_t)sizeof(double) ||
        v_buf.len < n * (Py_ssize_t)sizeof(double)) {
        PyErr_SetString(PyExc_ValueError,
                        "p and g must hold the same number of float32 "
                        "elements and m and v the same number of "
                        "float64 elements");
        PyBuffer_Release(&p_buf);
        PyBuffer_Release(&g_buf);
        PyBuffer_Release(&m_buf);
        PyBuffer_Release(&v_buf);
        return NULL;
    }

    float *p = (float *)p_buf.buf;
    const float *g = (const float *)g_buf.buf;
    double *m = (double *)m_buf.buf;
    double *v = (double *)v_buf.buf;
    if (decoupled && wd != 0.0) {
        for (Py_ssize_t i = 0; i < n; i++)
            p[i] = (float)((double)p[i] - lr * wd * (double)p[i]);
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        double gi = (double)g[i];
        if (!decoupled && wd != 0.0)
            gi += wd * (double)p[i];
        m[i] = b1 * m[i] + (1.0 - b1) * gi;
        v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
        double m_hat = m[i] / bc1;
        double v_hat = v[i] / bc2;
        p[i] = (float)((double)p[i] -
                       lr * m_hat / (sqrt(v_hat) + eps));
    }

    PyBuffer_Release(&p_buf);
    PyBuffer_Release(&g_buf);
    PyBuffer_Release(&m_buf);
    PyBuffer_Release(&v_buf);
    Py_RETURN_NONE;
}

/* --- scalar sum ------------------------------------------------------- */
/* sum_all(x, n) -> float
 * Neumaier compensated sum of n float32 elements, in order —
 * matching CPython 3.12's sum(float(v) for v in x) exactly (the
 * Day 25 lesson, same as clip_grads). Day 27's _reduce_grad
 * profile: the scalar-sum branch is only 402 calls/epoch but
 * 0.025 ms/call (a Python generator sum over up to 3,072
 * elements) — the most expensive _reduce_grad case per call.
 */
static PyObject *
darkcore_sum_all(PyObject *self, PyObject *args)
{
    PyObject *x_obj;
    Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "On", &x_obj, &n))
        return NULL;
    if (n < 0) {
        PyErr_SetString(PyExc_ValueError, "n must be >= 0");
        return NULL;
    }
    Py_buffer x_buf;
    if (get_float_buffer(x_obj, &x_buf, "x") < 0) return NULL;
    if (check_len(&x_buf, n, "x") < 0) {
        PyBuffer_Release(&x_buf);
        return NULL;
    }
    const float *x = (const float *)x_buf.buf;
    double sum = 0.0, comp = 0.0;
    for (Py_ssize_t i = 0; i < n; i++) {
        double term = (double)x[i];
        double t = sum + term;
        if (fabs(sum) >= fabs(term))
            comp += (sum - t) + term;
        else
            comp += (term - t) + sum;
        sum = t;
    }
    PyBuffer_Release(&x_buf);
    return PyFloat_FromDouble(sum + comp);
}

/* --- grad clipping ---------------------------------------------------- */
/* clip_grads(grads, max_norm) -> total norm (float)
 * grads: sequence of writable float32 buffers (the params' grads).
 * Day 27: with the Adam step in C, clip_grad_norm_ is the rest of
 * clip+step — its norm is a Python generator sum over every grad
 * element (probe: 0.077s/51 calls norm-only on the epoch shapes).
 * One call for all grads: the sum of squares uses Neumaier
 * compensated summation in the same element order, because
 * CPython 3.12's sum() does (Day 25) — a naive C sum would differ
 * by ~1 ulp on some inputs and move the scale, hence the
 * trajectory, across the C toggle. Scaling is g[i] *= scale in
 * double, stored float32, like the Python loop. Returns the
 * pre-clip total norm; no scaling when total <= max_norm or 0.
 */
static PyObject *
darkcore_clip_grads(PyObject *self, PyObject *args)
{
    PyObject *grads_obj;
    double max_norm;
    if (!PyArg_ParseTuple(args, "Od", &grads_obj, &max_norm))
        return NULL;
    Py_ssize_t count = PySequence_Size(grads_obj);
    if (count < 0)
        return NULL;
    Py_buffer *bufs = PyMem_Calloc(count ? count : 1, sizeof(Py_buffer));
    if (bufs == NULL)
        return PyErr_NoMemory();
    Py_ssize_t opened = 0;
    for (Py_ssize_t i = 0; i < count; i++) {
        PyObject *item = PySequence_GetItem(grads_obj, i);
        if (item == NULL)
            goto fail;
        int rc = PyObject_GetBuffer(item, &bufs[i], PyBUF_WRITABLE);
        Py_DECREF(item);
        if (rc < 0)
            goto fail;
        opened++;
        if (bufs[i].len % (Py_ssize_t)sizeof(float) != 0) {
            PyErr_SetString(PyExc_ValueError,
                            "grad length is not a multiple of 4 bytes");
            goto fail;
        }
    }
    {
        double sum = 0.0, comp = 0.0;
        for (Py_ssize_t i = 0; i < count; i++) {
            const float *g = (const float *)bufs[i].buf;
            Py_ssize_t n = bufs[i].len / (Py_ssize_t)sizeof(float);
            for (Py_ssize_t j = 0; j < n; j++) {
                double x = (double)g[j];
                double term = x * x;
                double t = sum + term;
                if (fabs(sum) >= fabs(term))
                    comp += (sum - t) + term;
                else
                    comp += (term - t) + sum;
                sum = t;
            }
        }
        double total = sqrt(sum + comp);
        if (!(total <= max_norm || total == 0.0)) {
            double scale = max_norm / total;
            for (Py_ssize_t i = 0; i < count; i++) {
                float *g = (float *)bufs[i].buf;
                Py_ssize_t n = bufs[i].len / (Py_ssize_t)sizeof(float);
                for (Py_ssize_t j = 0; j < n; j++)
                    g[j] = (float)((double)g[j] * scale);
            }
        }
        for (Py_ssize_t i = 0; i < opened; i++)
            PyBuffer_Release(&bufs[i]);
        PyMem_Free(bufs);
        return PyFloat_FromDouble(total);
    }
fail:
    for (Py_ssize_t i = 0; i < opened; i++)
        PyBuffer_Release(&bufs[i]);
    PyMem_Free(bufs);
    return NULL;
}

/* --- fused SGD step -------------------------------------------------- */
/* fused_sgd(p, g, v_or_None, lr, momentum, wd) -> velocity bytes or None
 * p: writable float32 buffer (params, updated in place).
 * g: readable float32 buffer (grads, same length as p).
 * v: writable float32 buffer (velocity, same length) or None.
 * Per element, in one C pass (same maths as optim.SGD / the Python
 * fused_sgd_step_py, computed in double and rounded once per store
 * so the results match the Python loop to float32 rounding):
 *   with momentum:  gv = g[i] + wd*p[i]; v[i] = momentum*v[i] + gv;
 *                   p[i] -= lr*v[i]
 *   without:        p[i] -= lr*(g[i] + wd*p[i])
 * When momentum != 0 and no velocity is passed, a zeroed velocity is
 * created and returned as bytes (the Python side wraps it in an
 * array('f') and keeps it as the state). Otherwise returns None.
 */
static PyObject *
darkcore_fused_sgd(PyObject *self, PyObject *args)
{
    PyObject *p_obj, *g_obj, *v_obj;
    double lr, momentum, wd;
    if (!PyArg_ParseTuple(args, "OOOddd", &p_obj, &g_obj, &v_obj,
                          &lr, &momentum, &wd))
        return NULL;
    int have_v = (v_obj != Py_None);
    if (momentum == 0.0)
        have_v = 0;  /* no velocity is touched without momentum */

    Py_buffer p_buf, g_buf, v_buf;
    memset(&v_buf, 0, sizeof(v_buf));
    if (PyObject_GetBuffer(p_obj, &p_buf, PyBUF_WRITABLE) < 0)
        return NULL;
    if (PyObject_GetBuffer(g_obj, &g_buf, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&p_buf);
        return NULL;
    }
    if (have_v && PyObject_GetBuffer(v_obj, &v_buf, PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&p_buf);
        PyBuffer_Release(&g_buf);
        return NULL;
    }
    Py_ssize_t n = p_buf.len / (Py_ssize_t)sizeof(float);
    if (p_buf.len % (Py_ssize_t)sizeof(float) != 0 ||
        g_buf.len < n * (Py_ssize_t)sizeof(float) ||
        (have_v && v_buf.len < n * (Py_ssize_t)sizeof(float))) {
        PyErr_SetString(PyExc_ValueError,
                        "p, g and v (when given) must hold the same "
                        "number of float32 elements");
        PyBuffer_Release(&p_buf);
        PyBuffer_Release(&g_buf);
        if (have_v)
            PyBuffer_Release(&v_buf);
        return NULL;
    }

    float *p = (float *)p_buf.buf;
    const float *g = (const float *)g_buf.buf;
    float *v = have_v ? (float *)v_buf.buf : NULL;
    PyObject *created = NULL;
    if (momentum != 0.0 && !have_v) {
        created = PyBytes_FromStringAndSize(
            NULL, n * (Py_ssize_t)sizeof(float));
        if (created == NULL) {
            PyBuffer_Release(&p_buf);
            PyBuffer_Release(&g_buf);
            return NULL;
        }
        v = (float *)PyBytes_AS_STRING(created);
        memset(v, 0, (size_t)(n * sizeof(float)));
    }

    if (momentum != 0.0) {
        /* Same evaluation order as the Python loop
         * (mo*v + g + wd*p, left to right) so results match it to
         * float32 rounding. */
        for (Py_ssize_t i = 0; i < n; i++) {
            v[i] = (float)(momentum * (double)v[i] + (double)g[i] +
                           wd * (double)p[i]);
            p[i] = (float)((double)p[i] - lr * (double)v[i]);
        }
    } else {
        for (Py_ssize_t i = 0; i < n; i++)
            p[i] = (float)((double)p[i] -
                           lr * ((double)g[i] + wd * (double)p[i]));
    }

    PyBuffer_Release(&p_buf);
    PyBuffer_Release(&g_buf);
    if (have_v)
        PyBuffer_Release(&v_buf);
    if (created != NULL)
        return created;
    Py_RETURN_NONE;
}

/* --- module ----------------------------------------------------------- */

static PyMethodDef DarkcoreMethods[] = {
    {"matmul", darkcore_matmul, METH_VARARGS,
     "matmul(a, b, m, k, n, block=32) -> bytes: tiled float32 matmul."},
    {"matmul_t", darkcore_matmul_t, METH_VARARGS,
     "matmul_t(a, b, m, k, n) -> bytes: A @ B.T for A (m,k), B (n,k), "
     "the forward of Tensor.matmul_t, no transposed copy."},
    {"matmul_fwd", darkcore_matmul_fwd, METH_VARARGS,
     "matmul_fwd(a, b, m, k, n) -> bytes: A @ B for A (m,k), B (k,n), "
     "the forward of Tensor.__matmul__ with double accumulation."},
    {"matmul_grads", darkcore_matmul_grads, METH_VARARGS,
     "matmul_grads(g, a, b, m, k, n) -> (bytes, bytes): "
     "grad_a = G @ B.T, grad_b = A.T @ G for a matmul backward."},
    {"matmul_t_grads", darkcore_matmul_t_grads, METH_VARARGS,
     "matmul_t_grads(g, a, b, m, k, n) -> (bytes, bytes): "
     "grad_a = G @ B, grad_b = G.T @ A for a matmul_t backward."},
    {"mul_grads", darkcore_mul_grads, METH_VARARGS,
     "mul_grads(g, a, b, n) -> (bytes, bytes): "
     "grad_a = G * B, grad_b = G * A for a same-shape mul backward."},
    {"mul_grads_broadcast", darkcore_mul_grads_broadcast, METH_VARARGS,
     "mul_grads_broadcast(g, a, b, rows, cols) -> (bytes, bytes): "
     "grad_a = G * B (rows, cols), grad_b = column sums of G * A "
     "for an (m, n) * (n,) broadcast mul backward."},
    {"gelu_grads", darkcore_gelu_grads, METH_VARARGS,
     "gelu_grads(g, x, t, n, c, a) -> bytes: "
     "the exact-tanh GELU grad from the upstream grad, the live "
     "input and the saved tanh(u) values."},
    {"gelu_fwd", darkcore_gelu_fwd, METH_VARARGS,
     "gelu_fwd(x, n, c, a) -> (bytes, bytes): "
     "the exact-tanh GELU forward (out and the saved tanh(u) values) "
     "in one call."},
    {"layer_norm_fwd", darkcore_layer_norm_fwd, METH_VARARGS,
     "layer_norm_fwd(x, rows, cols, eps) -> (bytes, bytes, bytes): "
     "per-row LayerNorm (out, x_hat, per-row inv_std) in one call."},
    {"layer_norm_grads", darkcore_layer_norm_grads, METH_VARARGS,
     "layer_norm_grads(g, x_hat, inv_std, rows, cols) -> bytes: "
     "dx = inv * (dy - mean(dy) - x_hat * mean(dy * x_hat)) per row, "
     "the LayerNorm backward."},
    {"softmax_grads", darkcore_softmax_grads, METH_VARARGS,
     "softmax_grads(g, s, rows, cols, dim) -> bytes: "
     "the softmax Jacobian applied to the upstream grad, per slice "
     "(dim 1 row-wise, dim 0 column-wise)."},
    {"softmax_fwd", darkcore_softmax_fwd, METH_VARARGS,
     "softmax_fwd(x, rows, cols, dim) -> bytes: "
     "the softmax forward, max-subtracted per slice "
     "(dim 1 row-wise, dim 0 column-wise)."},
    {"narrow_fwd", darkcore_narrow_fwd, METH_VARARGS,
     "narrow_fwd(x, rows, cols, dim, start, length) -> bytes: "
     "the sliced block copied out (dim 0 row block, dim 1 "
     "column block)."},
    {"narrow_grad", darkcore_narrow_grad, METH_VARARGS,
     "narrow_grad(g, rows, cols, dim, start, length) -> bytes: "
     "the upstream grad scattered into the sliced block of a "
     "zeroed (rows, cols) buffer (dim 0 row block, dim 1 "
     "column block)."},
    {"narrow_scatter_into", darkcore_narrow_scatter_into, METH_VARARGS,
     "narrow_scatter_into(dst, g, rows, cols, dim, start, length) "
     "-> None: zero dst, then scatter g into its sliced block "
     "in place (the bytes-free form of narrow_grad)."},
    {"tanh_fwd", darkcore_tanh_fwd, METH_VARARGS,
     "tanh_fwd(x, n) -> bytes: elementwise tanh in one call."},
    {"tanh_grads", darkcore_tanh_grads, METH_VARARGS,
     "tanh_grads(g, out, n) -> bytes: "
     "grad = g * (1 - out^2) for a tanh backward."},
    {"unary_fwd", darkcore_unary_fwd, METH_VARARGS,
     "unary_fwd(x, n, op) -> bytes: "
     "exp (op 0), log (op 1), neg (op 2) or tanh (op 3), elementwise."},
    {"unary_grads", darkcore_unary_grads, METH_VARARGS,
     "unary_grads(g, v, n, op) -> bytes: "
     "g*exp(x) (op 0), g/x (op 1), -g (op 2) or g*(1-tanh(x)^2) (op 3), v is the input."},
    {"reduce_rows", darkcore_reduce_rows, METH_VARARGS,
     "reduce_rows(g, rows, cols) -> bytes: column sums of a "
     "(rows, cols) grad, the (m, n) -> (n,) broadcast reduction."},
    {"broadcast_op", darkcore_broadcast_op, METH_VARARGS,
     "broadcast_op(a, b, rows, cols, op) -> bytes: "
     "out[i] = a[i] OP b[i % cols], op 0=add, 1=sub, 2=mul — the "
     "(m, n) + (n,) bias-add forward (rows=1 is same-shape)."},
    {"scalar_grad", darkcore_scalar_grad, METH_VARARGS,
     "scalar_grad(g, s, n, op) -> bytes: "
     "g * s (op 0) or g / s (op 1) — the scalar mul/div backward."},
    {"scalar_op", darkcore_scalar_op, METH_VARARGS,
     "scalar_op(x, s, n, op) -> bytes: "
     "x + s (op 0), x - s (op 1) or x * s (op 2) — the scalar "
     "add/sub/mul forward, s kept as a double."},
    {"accum", darkcore_accum, METH_VARARGS,
     "accum(dst, src) -> None: in-place dst[i] += src[i] over "
     "float32 buffers of the same length."},
    {"fused_linear_relu", darkcore_fused_linear_relu, METH_VARARGS,
     "fused_linear_relu(x, w, b, batch, in_f, out_f) -> (bytes, bytes)."},
    {"adam_step", darkcore_adam_step, METH_VARARGS,
     "adam_step(p, g, m, v, lr, b1, b2, bc1, bc2, eps, wd, decoupled) "
     "-> None: in-place Adam/AdamW step (m/v float64)."},
    {"sum_all", darkcore_sum_all, METH_VARARGS,
     "sum_all(x, n) -> float: Neumaier compensated sum of n "
     "float32 elements, matching CPython 3.12 sum()."},
    {"clip_grads", darkcore_clip_grads, METH_VARARGS,
     "clip_grads(grads, max_norm) -> total norm: Neumaier sum of "
     "squares over all grad buffers, in-place scale if over budget."},
    {"fused_sgd", darkcore_fused_sgd, METH_VARARGS,
     "fused_sgd(p, g, v_or_None, lr, momentum, wd) -> bytes or None: "
     "in-place fused SGD step."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef darkcore_module = {
    PyModuleDef_HEAD_INIT, "_darkcore",
    "DarkCore C core: tiled matmul + fused linear+ReLU (optional).",
    -1, DarkcoreMethods,
};

PyMODINIT_FUNC
PyInit__darkcore(void)
{
    return PyModule_Create(&darkcore_module);
}
