/* Place CUDA/HIP device images before the host code segment.
 *
 * The CUDA and ROCm device images (.nv_fatbin, __nv_relfatbin, .hip_fatbin
 * and clang offload bundles) are pure data. They are reached only through
 * absolute 64-bit pointers in the fatbin registration control structures
 * (__fatBinC_wrapper_t in .nvFatBinSegment and the clang offload bundle
 * registrars), which the linker emits as R_X86_64_64 / RELATIVE relocations.
 * No PC32-relative reference ever targets them.
 *
 * The combined CUDA+HIP shared core is two-plus GiB of sections, and nvcc
 * keeps both the pre-link relocatable images (__nv_relfatbin) and the
 * device-linked module (.nv_fatbin) in the final shared object (clang's
 * offload bundles behave the same way on the HIP side). lld places those
 * orphan sections after the scripted ones; with rodata and text around the
 * images on both sides, host code and host data end up multi-GiB apart and
 * the host linker fails with R_X86_64_PC32 out of range (ld.lld,
 * "Build and stage PR test-runner", span ~2.235 GiB; master is just under
 * the limit, so any growth breaks the link). Hoisting the images before
 * .text keeps the images at the lowest addresses and leaves .text, .rodata,
 * .eh_frame and the exception tables adjacent, so the PC32-relevant span is
 * a few hundred MiB instead. The cost is one large read-only mapping at the
 * front of the library; every byte and every registration pointer is
 * preserved.
 *
 * The fragment only reorders named sections. Unknown or future section
 * names are untouched by ld/lld orphan placement rules, so it cannot drop
 * content; the build-time span reporter (cmake/CoreLinkLayout.py) prints
 * the final host span and fails with a precise diagnostic at 1.9 GiB.
 *
 * Applied to llaminar2_core only when it is a shared library built with
 * CUDA and/or HIP device code (src/v2/CMakeLists.txt).
 */
SECTIONS
{
  .nv_fatbin : { *(.nv_fatbin) *(.nv_fatbin.*) }
  __nv_relfatbin : { *(__nv_relfatbin) *(__nv_relfatbin.*) }
  .hip_fatbin : { *(.hip_fatbin) *(.hip_fatbin.*) }
  __CLANG_OFFLOAD_BUNDLE__ : { *(__CLANG_OFFLOAD_BUNDLE__*) }
}
INSERT BEFORE .text;
