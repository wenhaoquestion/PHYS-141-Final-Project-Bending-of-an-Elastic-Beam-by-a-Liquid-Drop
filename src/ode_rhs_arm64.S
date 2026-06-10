// ARM64 assembly kernels used by the elastocapillary solver.
//
// The state vector has seven double-precision entries:
//   z[0] = x              horizontal centerline position
//   z[1] = y              vertical centerline position
//   z[2] = theta          tangent angle
//   z[3] = m              curvature / moment variable
//   z[4] = lambda         horizontal internal force-like variable
//   z[5] = mu             vertical internal force-like variable
//   z[6] = area integral  accumulated x*sin(theta) contribution
//
// These routines intentionally mirror the C++ reference implementation in
// solver.cpp.  The assembly path removes C++ container overhead in the ODE
// right-hand side, one Dormand-Prince 5(4) step, and the normal-equation
// accumulation used by the least-squares solve.

.section __TEXT,__text,regular,pure_instructions
.build_version macos, 11, 0
.globl _ode_rhs_arm64
.p2align 2

// void ode_rhs_arm64(const double* z, double P, double kappa, double* out)
// macOS arm64 ABI: z=x0, P=d0, kappa=d1, out=x1.
// P is signed: positive beta gives the original upper circular meniscus, while
// negative beta/lower meniscus solutions pass a negative Laplace multiplier.
//
// Computes out = f(z; P, kappa):
//   out[0] = dx/ds             = cos(theta)
//   out[1] = dy/ds             = sin(theta)
//   out[2] = dtheta/ds         = m
//   out[3] = dm/ds             = (-lambda*sin(theta) + mu*cos(theta)) / kappa
//   out[4] = dlambda/ds        = P*sin(theta)
//   out[5] = dmu/ds            = -P*cos(theta)
//   out[6] = d(area)/ds        = x*sin(theta)
_ode_rhs_arm64:
    // Reserve a small frame and save FP/LR.  The calls to libm _cos and _sin
    // can clobber argument registers, so inputs and temporaries are spilled.
    sub sp, sp, #128
    stp x29, x30, [sp, #112]
    add x29, sp, #112

    str x0, [sp, #0]       // z
    str x1, [sp, #8]       // out
    str d0, [sp, #16]      // P
    str d1, [sp, #24]      // kappa

    // Evaluate cos(theta) and sin(theta) once, then reuse both values for all
    // seven derivative components.
    ldr d0, [x0, #16]      // theta = z[2]
    str d0, [sp, #32]
    bl _cos
    str d0, [sp, #40]      // cos(theta)

    ldr d0, [sp, #32]
    bl _sin
    str d0, [sp, #48]      // sin(theta)

    ldr x0, [sp, #0]
    ldr x1, [sp, #8]
    ldr d0, [sp, #40]      // cos(theta)
    ldr d1, [sp, #48]      // sin(theta)
    ldr d2, [x0, #0]       // x
    ldr d3, [x0, #24]      // m
    ldr d4, [x0, #32]      // lambda
    ldr d5, [x0, #40]      // mu
    ldr d6, [sp, #16]      // P
    ldr d7, [sp, #24]      // kappa

    // First three equations are direct kinematic relations.
    str d0, [x1, #0]       // dx/ds = cos(theta)
    str d1, [x1, #8]       // dy/ds = sin(theta)
    str d3, [x1, #16]      // dtheta/ds = m

    // dm/ds combines the internal-force terms and divides by bending rigidity.
    fmul d16, d4, d1       // lambda * sin(theta)
    fneg d16, d16
    fmadd d16, d5, d0, d16 // -lambda*sin(theta) + mu*cos(theta)
    fdiv d16, d16, d7
    str d16, [x1, #24]     // dm/ds

    // Force evolution terms driven by the signed pressure-like scalar P.
    fmul d17, d6, d1       // P * sin(theta)
    str d17, [x1, #32]

    fmul d18, d6, d0       // -P * cos(theta)
    fneg d18, d18
    str d18, [x1, #40]

    fmul d19, d2, d1       // x * sin(theta)
    str d19, [x1, #48]     // d(area integral)/ds

    ldp x29, x30, [sp, #112]
    add sp, sp, #128
    ret

// Stack layout for dormand_prince_step_arm64.
// Each k-vector and stage vector stores 7 doubles = 56 bytes.
// The scalar/pointer slots are kept at the front of the frame so calls to
// _ode_rhs_arm64 can reload arguments after clobbering volatile registers.
.set DP_Y_PTR, 0       // const double* y, original input state
.set DP_Y5_PTR, 8      // double* y5, fifth-order output state
.set DP_ERR_PTR, 16    // double* error, embedded error estimate y5 - y4
.set DP_H, 24          // step size h
.set DP_P, 32          // pressure/load parameter P
.set DP_KAPPA, 40      // bending rigidity kappa
.set DP_K1, 48         // k1 = f(y)
.set DP_K2, 104        // k2
.set DP_K3, 160        // k3
.set DP_K4, 216        // k4
.set DP_K5, 272        // k5
.set DP_K6, 328        // k6
.set DP_K7, 384        // k7, reused only for the embedded fourth-order estimate
.set DP_STAGE, 440     // temporary stage state passed to _ode_rhs_arm64

// Load one 64-bit floating-point literal from the Mach-O literal section.
// adrp obtains the page address and PAGEOFF indexes the label within that page.
.macro load_fp64 fpreg, label
    adrp x15, \label@PAGE
    ldr \fpreg, [x15, \label@PAGEOFF]
.endm

// Load a Dormand-Prince coefficient and multiply it by h immediately.
// The stage builders can then compute y[i] + (h*c_j)*k_j[i].
.macro load_scaled_coef fpreg, label
    ldr d31, [sp, #DP_H]
    load_fp64 \fpreg, \label
    fmul \fpreg, \fpreg, d31
.endm

// Build a temporary stage with one previous slope:
//   stage[i] = y[i] + h*c1*k1[i], i = 0..6.
.macro build_stage_1 out_off, k1_off, c1
    ldr x4, [sp, #DP_Y_PTR]
    add x5, sp, #\k1_off
    add x6, sp, #\out_off
    load_scaled_coef d30, \c1
    mov x7, #0
1:
    // Addressing mode [base, index, lsl #3] selects double element index.
    ldr d0, [x4, x7, lsl #3]
    ldr d1, [x5, x7, lsl #3]
    fmul d1, d1, d30
    fadd d0, d0, d1
    str d0, [x6, x7, lsl #3]
    add x7, x7, #1
    cmp x7, #7
    b.lt 1b
.endm

// Build a stage with two previous slopes:
//   stage[i] = y[i] + h*(c1*k1[i] + c2*k2[i]).
.macro build_stage_2 out_off, k1_off, c1, k2_off, c2
    ldr x4, [sp, #DP_Y_PTR]
    add x5, sp, #\k1_off
    add x6, sp, #\k2_off
    add x7, sp, #\out_off
    load_scaled_coef d30, \c1
    load_scaled_coef d29, \c2
    mov x8, #0
1:
    ldr d0, [x4, x8, lsl #3]
    ldr d1, [x5, x8, lsl #3]
    fmul d1, d1, d30
    fadd d0, d0, d1
    ldr d2, [x6, x8, lsl #3]
    fmul d2, d2, d29
    fadd d0, d0, d2
    str d0, [x7, x8, lsl #3]
    add x8, x8, #1
    cmp x8, #7
    b.lt 1b
.endm

// Build a stage with three previous slopes:
//   stage[i] = y[i] + h*(c1*k1[i] + c2*k2[i] + c3*k3[i]).
.macro build_stage_3 out_off, k1_off, c1, k2_off, c2, k3_off, c3
    ldr x4, [sp, #DP_Y_PTR]
    add x5, sp, #\k1_off
    add x6, sp, #\k2_off
    add x7, sp, #\k3_off
    add x8, sp, #\out_off
    load_scaled_coef d30, \c1
    load_scaled_coef d29, \c2
    load_scaled_coef d28, \c3
    mov x9, #0
1:
    ldr d0, [x4, x9, lsl #3]
    ldr d1, [x5, x9, lsl #3]
    fmul d1, d1, d30
    fadd d0, d0, d1
    ldr d2, [x6, x9, lsl #3]
    fmul d2, d2, d29
    fadd d0, d0, d2
    ldr d3, [x7, x9, lsl #3]
    fmul d3, d3, d28
    fadd d0, d0, d3
    str d0, [x8, x9, lsl #3]
    add x9, x9, #1
    cmp x9, #7
    b.lt 1b
.endm

// Build a stage with four previous slopes:
//   stage[i] = y[i] + h*(c1*k1[i] + c2*k2[i] + c3*k3[i] + c4*k4[i]).
.macro build_stage_4 out_off, k1_off, c1, k2_off, c2, k3_off, c3, k4_off, c4
    ldr x4, [sp, #DP_Y_PTR]
    add x5, sp, #\k1_off
    add x6, sp, #\k2_off
    add x7, sp, #\k3_off
    add x8, sp, #\k4_off
    add x9, sp, #\out_off
    load_scaled_coef d30, \c1
    load_scaled_coef d29, \c2
    load_scaled_coef d28, \c3
    load_scaled_coef d27, \c4
    mov x10, #0
1:
    ldr d0, [x4, x10, lsl #3]
    ldr d1, [x5, x10, lsl #3]
    fmul d1, d1, d30
    fadd d0, d0, d1
    ldr d2, [x6, x10, lsl #3]
    fmul d2, d2, d29
    fadd d0, d0, d2
    ldr d3, [x7, x10, lsl #3]
    fmul d3, d3, d28
    fadd d0, d0, d3
    ldr d4, [x8, x10, lsl #3]
    fmul d4, d4, d27
    fadd d0, d0, d4
    str d0, [x9, x10, lsl #3]
    add x10, x10, #1
    cmp x10, #7
    b.lt 1b
.endm

// Build a stage with five previous slopes.  This is also used for k7 because
// the DP5(4) tableau skips k2 in its final fifth-order combination; callers can
// pass whichever k-vector offsets and coefficient labels are needed.
.macro build_stage_5 out_off, k1_off, c1, k2_off, c2, k3_off, c3, k4_off, c4, k5_off, c5
    ldr x4, [sp, #DP_Y_PTR]
    add x5, sp, #\k1_off
    add x6, sp, #\k2_off
    add x7, sp, #\k3_off
    add x8, sp, #\k4_off
    add x9, sp, #\k5_off
    add x10, sp, #\out_off
    load_scaled_coef d30, \c1
    load_scaled_coef d29, \c2
    load_scaled_coef d28, \c3
    load_scaled_coef d27, \c4
    load_scaled_coef d26, \c5
    mov x11, #0
1:
    ldr d0, [x4, x11, lsl #3]
    ldr d1, [x5, x11, lsl #3]
    fmul d1, d1, d30
    fadd d0, d0, d1
    ldr d2, [x6, x11, lsl #3]
    fmul d2, d2, d29
    fadd d0, d0, d2
    ldr d3, [x7, x11, lsl #3]
    fmul d3, d3, d28
    fadd d0, d0, d3
    ldr d4, [x8, x11, lsl #3]
    fmul d4, d4, d27
    fadd d0, d0, d4
    ldr d5, [x9, x11, lsl #3]
    fmul d5, d5, d26
    fadd d0, d0, d5
    str d0, [x10, x11, lsl #3]
    add x11, x11, #1
    cmp x11, #7
    b.lt 1b
.endm

.globl _dormand_prince_step_arm64
.p2align 2

// void dormand_prince_step_arm64(const double* y, double h, double P,
//                                double kappa, double* y5, double* error)
// macOS arm64 ABI: y=x0, y5=x1, error=x2, h=d0, P=d1, kappa=d2.
//
// Performs one Dormand-Prince 5(4) Runge-Kutta step for the 7-component state.
// The independent variable t/s does not appear explicitly in this ODE, so the
// stage times are not stored.  Only stage states and slope vectors are needed.
//
// Output:
//   y5[i]    = fifth-order solution after one step
//   error[i] = y5[i] - y4[i], where y4 is the embedded fourth-order estimate
_dormand_prince_step_arm64:
    // 512 bytes cover saved FP/LR plus scalar arguments, k1..k7, and one
    // temporary stage vector.  The frame size preserves 16-byte stack alignment.
    sub sp, sp, #512
    stp x29, x30, [sp, #496]
    add x29, sp, #496

    // Save all public arguments because every call to _ode_rhs_arm64 follows
    // the platform ABI and may overwrite x0-x18 and d0-d7.
    str x0, [sp, #DP_Y_PTR]
    str x1, [sp, #DP_Y5_PTR]
    str x2, [sp, #DP_ERR_PTR]
    str d0, [sp, #DP_H]
    str d1, [sp, #DP_P]
    str d2, [sp, #DP_KAPPA]

    // k1 = f(y)
    ldr x0, [sp, #DP_Y_PTR]
    add x1, sp, #DP_K1
    ldr d0, [sp, #DP_P]
    ldr d1, [sp, #DP_KAPPA]
    bl _ode_rhs_arm64

    // k2 = f(y + h*(1/5)*k1)
    build_stage_1 DP_STAGE, DP_K1, Ldp_c_1_5
    add x0, sp, #DP_STAGE
    add x1, sp, #DP_K2
    ldr d0, [sp, #DP_P]
    ldr d1, [sp, #DP_KAPPA]
    bl _ode_rhs_arm64

    // k3 = f(y + h*((3/40)*k1 + (9/40)*k2))
    build_stage_2 DP_STAGE, DP_K1, Ldp_c_3_40, DP_K2, Ldp_c_9_40
    add x0, sp, #DP_STAGE
    add x1, sp, #DP_K3
    ldr d0, [sp, #DP_P]
    ldr d1, [sp, #DP_KAPPA]
    bl _ode_rhs_arm64

    // k4 = f(y + h*((44/45)*k1 - (56/15)*k2 + (32/9)*k3))
    build_stage_3 DP_STAGE, DP_K1, Ldp_c_44_45, DP_K2, Ldp_c_m56_15, DP_K3, Ldp_c_32_9
    add x0, sp, #DP_STAGE
    add x1, sp, #DP_K4
    ldr d0, [sp, #DP_P]
    ldr d1, [sp, #DP_KAPPA]
    bl _ode_rhs_arm64

    // k5 = f(y + h*((19372/6561)*k1 - (25360/2187)*k2
    //              + (64448/6561)*k3 - (212/729)*k4))
    build_stage_4 DP_STAGE, DP_K1, Ldp_c_19372_6561, DP_K2, Ldp_c_m25360_2187, DP_K3, Ldp_c_64448_6561, DP_K4, Ldp_c_m212_729
    add x0, sp, #DP_STAGE
    add x1, sp, #DP_K5
    ldr d0, [sp, #DP_P]
    ldr d1, [sp, #DP_KAPPA]
    bl _ode_rhs_arm64

    // k6 = f(y + h*((9017/3168)*k1 - (355/33)*k2
    //              + (46732/5247)*k3 + (49/176)*k4
    //              - (5103/18656)*k5))
    build_stage_5 DP_STAGE, DP_K1, Ldp_c_9017_3168, DP_K2, Ldp_c_m355_33, DP_K3, Ldp_c_46732_5247, DP_K4, Ldp_c_49_176, DP_K5, Ldp_c_m5103_18656
    add x0, sp, #DP_STAGE
    add x1, sp, #DP_K6
    ldr d0, [sp, #DP_P]
    ldr d1, [sp, #DP_KAPPA]
    bl _ode_rhs_arm64

    // k7 is evaluated at the fifth-order endpoint.  Its stage state is the
    // same combination later stored into y5.
    build_stage_5 DP_STAGE, DP_K1, Ldp_c_35_384, DP_K3, Ldp_c_500_1113, DP_K4, Ldp_c_125_192, DP_K5, Ldp_c_m2187_6784, DP_K6, Ldp_c_11_84
    add x0, sp, #DP_STAGE
    add x1, sp, #DP_K7
    ldr d0, [sp, #DP_P]
    ldr d1, [sp, #DP_KAPPA]
    bl _ode_rhs_arm64

    // Store the fifth-order solution:
    //   y5 = y + h*((35/384)*k1 + (500/1113)*k3 + (125/192)*k4
    //            - (2187/6784)*k5 + (11/84)*k6)
    // Note that k2 and k7 have zero weight in this fifth-order formula.
    ldr x4, [sp, #DP_Y_PTR]
    add x5, sp, #DP_K1
    add x6, sp, #DP_K3
    add x7, sp, #DP_K4
    add x8, sp, #DP_K5
    add x9, sp, #DP_K6
    ldr x10, [sp, #DP_Y5_PTR]
    load_scaled_coef d30, Ldp_c_35_384
    load_scaled_coef d29, Ldp_c_500_1113
    load_scaled_coef d28, Ldp_c_125_192
    load_scaled_coef d27, Ldp_c_m2187_6784
    load_scaled_coef d26, Ldp_c_11_84
    mov x11, #0
Lstore_y5_loop:
    // Accumulate one component of y5.  The loop body is written explicitly to
    // keep register use predictable and avoid temporary arrays.
    ldr d0, [x4, x11, lsl #3]
    ldr d1, [x5, x11, lsl #3]
    fmul d1, d1, d30
    fadd d0, d0, d1
    ldr d2, [x6, x11, lsl #3]
    fmul d2, d2, d29
    fadd d0, d0, d2
    ldr d3, [x7, x11, lsl #3]
    fmul d3, d3, d28
    fadd d0, d0, d3
    ldr d4, [x8, x11, lsl #3]
    fmul d4, d4, d27
    fadd d0, d0, d4
    ldr d5, [x9, x11, lsl #3]
    fmul d5, d5, d26
    fadd d0, d0, d5
    str d0, [x10, x11, lsl #3]
    add x11, x11, #1
    cmp x11, #7
    b.lt Lstore_y5_loop

    // Build the embedded fourth-order solution y4 in d0, then subtract it from
    // the y5 value just stored.  The caller uses this error vector to adapt h.
    //
    //   y4 = y + h*((5179/57600)*k1 + (7571/16695)*k3
    //            + (393/640)*k4 - (92097/339200)*k5
    //            + (187/2100)*k6 + (1/40)*k7)
    //   error = y5 - y4
    ldr x4, [sp, #DP_Y_PTR]
    add x5, sp, #DP_K1
    add x6, sp, #DP_K3
    add x7, sp, #DP_K4
    add x8, sp, #DP_K5
    add x9, sp, #DP_K6
    add x10, sp, #DP_K7
    ldr x11, [sp, #DP_Y5_PTR]
    ldr x12, [sp, #DP_ERR_PTR]
    load_scaled_coef d30, Ldp_c_5179_57600
    load_scaled_coef d29, Ldp_c_7571_16695
    load_scaled_coef d28, Ldp_c_393_640
    load_scaled_coef d27, Ldp_c_m92097_339200
    load_scaled_coef d26, Ldp_c_187_2100
    load_scaled_coef d25, Ldp_c_1_40
    mov x13, #0
Lstore_error_loop:
    // d0 starts as y[i] and is incremented by each h*b4_j*k_j[i] term.
    ldr d0, [x4, x13, lsl #3]
    ldr d1, [x5, x13, lsl #3]
    fmul d1, d1, d30
    fadd d0, d0, d1
    ldr d2, [x6, x13, lsl #3]
    fmul d2, d2, d29
    fadd d0, d0, d2
    ldr d3, [x7, x13, lsl #3]
    fmul d3, d3, d28
    fadd d0, d0, d3
    ldr d4, [x8, x13, lsl #3]
    fmul d4, d4, d27
    fadd d0, d0, d4
    ldr d5, [x9, x13, lsl #3]
    fmul d5, d5, d26
    fadd d0, d0, d5
    ldr d6, [x10, x13, lsl #3]
    fmul d6, d6, d25
    fadd d0, d0, d6
    ldr d7, [x11, x13, lsl #3]    // y5[i]
    fsub d7, d7, d0
    str d7, [x12, x13, lsl #3]    // error[i] = y5[i] - y4[i]
    add x13, x13, #1
    cmp x13, #7
    b.lt Lstore_error_loop

    ldp x29, x30, [sp, #496]
    add sp, sp, #512
    ret

.globl _normal_equations_arm64
.p2align 2

// void normal_equations_arm64(const double* jac, const double* residual, double* jtj, double* g)
// jac is row-major 6x6. jtj is row-major 6x6 with indices [col][col2].
// macOS arm64 ABI: jac=x0, residual=x1, jtj=x2, g=x3.
//
// Forms the normal-equation pieces for a 6-variable least-squares solve:
//   g   = J^T r
//   jtj = J^T J
//
// The C++ caller adds Levenberg-Marquardt damping after this kernel returns.
_normal_equations_arm64:
    // Clear all 36 entries of the 6x6 J^T J matrix before accumulation.
    mov x4, #0
Lzero_jtj:
    cmp x4, #36
    b.ge Lzero_g_start
    str xzr, [x2, x4, lsl #3]
    add x4, x4, #1
    b Lzero_jtj

Lzero_g_start:
    // Clear the six entries of g = J^T r.
    mov x4, #0
Lzero_g:
    cmp x4, #6
    b.ge Lrow_start
    str xzr, [x3, x4, lsl #3]
    add x4, x4, #1
    b Lzero_g

Lrow_start:
    // Outer loop over measurement/residual rows.  For each row, reuse
    // residual[row] for every column in that row of J.
    mov x4, #0                    // row
    mov x10, #6
Lrow_loop:
    cmp x4, #6
    b.ge Lnormal_done
    mul x7, x4, x10               // row_base = row * 6
    ldr d1, [x1, x4, lsl #3]      // residual[row]

    mov x5, #0                    // col
Lcol_loop:
    // d0 = J[row][col].  This contributes to both g[col] and every element in
    // row "col" of J^T J.
    cmp x5, #6
    b.ge Lnext_row
    add x9, x7, x5
    ldr d0, [x0, x9, lsl #3]      // jac[row][col]

    ldr d2, [x3, x5, lsl #3]
    fmadd d2, d0, d1, d2
    str d2, [x3, x5, lsl #3]      // g[col] += jac[row][col] * residual[row]

    mul x11, x5, x10              // jtj row base = col * 6
    mov x6, #0                    // col2
Lcol2_loop:
    // Accumulate the dot product between column "col" and column "col2" of J.
    cmp x6, #6
    b.ge Lnext_col
    add x12, x7, x6
    ldr d4, [x0, x12, lsl #3]     // jac[row][col2]
    add x13, x11, x6
    ldr d3, [x2, x13, lsl #3]
    fmadd d3, d0, d4, d3
    str d3, [x2, x13, lsl #3]     // jtj[col][col2] += jac[row][col] * jac[row][col2]
    add x6, x6, #1
    b Lcol2_loop

Lnext_col:
    add x5, x5, #1
    b Lcol_loop

Lnext_row:
    add x4, x4, #1
    b Lrow_loop

Lnormal_done:
    ret

.section __TEXT,__literal8,8byte_literals
.p2align 3

// Dormand-Prince 5(4) tableau coefficients, stored as IEEE-754 doubles so the
// stage-building macros can load them with PC-relative addressing.
//
// Naming convention:
//   Ldp_c_A_B   means  A/B
//   Ldp_c_mA_B  means -A/B

// Stage 2: y + h*(1/5)*k1.
Ldp_c_1_5:
    .double 0.2

// Stage 3: y + h*((3/40)*k1 + (9/40)*k2).
Ldp_c_3_40:
    .double 0.075
Ldp_c_9_40:
    .double 0.225

// Stage 4: y + h*((44/45)*k1 - (56/15)*k2 + (32/9)*k3).
Ldp_c_44_45:
    .double 0.97777777777777775
Ldp_c_m56_15:
    .double -3.7333333333333334
Ldp_c_32_9:
    .double 3.5555555555555554

// Stage 5: coefficients applied to k1, k2, k3, and k4.
Ldp_c_19372_6561:
    .double 2.9525986892242035
Ldp_c_m25360_2187:
    .double -11.595793324188386
Ldp_c_64448_6561:
    .double 9.8228928516994367
Ldp_c_m212_729:
    .double -0.29080932784636488

// Stage 6: coefficients applied to k1 through k5.
Ldp_c_9017_3168:
    .double 2.8462752525252526
Ldp_c_m355_33:
    .double -10.757575757575758
Ldp_c_46732_5247:
    .double 8.9064227177434727
Ldp_c_49_176:
    .double 0.27840909090909088
Ldp_c_m5103_18656:
    .double -0.2735313036020583

// Fifth-order endpoint weights.  These also build the k7 stage state.
Ldp_c_35_384:
    .double 0.091145833333333329
Ldp_c_500_1113:
    .double 0.44923629829290207
Ldp_c_125_192:
    .double 0.65104166666666663
Ldp_c_m2187_6784:
    .double -0.322376179245283
Ldp_c_11_84:
    .double 0.13095238095238096

// Embedded fourth-order endpoint weights, used only to estimate local error.
Ldp_c_5179_57600:
    .double 0.089913194444444445
Ldp_c_7571_16695:
    .double 0.4534890685834082
Ldp_c_393_640:
    .double 0.6140625
Ldp_c_m92097_339200:
    .double -0.27151238207547169
Ldp_c_187_2100:
    .double 0.089047619047619043
Ldp_c_1_40:
    .double 0.025
