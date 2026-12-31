# Diagnostics that are compilation errors in every project target.
# Keep this list short: only warnings whose code has no defined or useful result.
include_guard(GLOBAL)

add_compile_options(
    # A value-returning function that can reach its end has undefined behaviour.
    "$<$<COMPILE_LANGUAGE:CXX>:-Werror=return-type>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror=return-type>"
    # 940: the same in device code.
    # 20044: `extern __device__` in a whole-program unit becomes a private
    # zero-filled variable, which nothing initializes and no link error reports.
    "$<$<COMPILE_LANGUAGE:CUDA>:--diag-error=940,20044>")
