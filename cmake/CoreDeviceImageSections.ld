/* Place CUDA/HIP device images after the dynamic relocations.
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
 * offload bundles behave the same way on the HIP side). If the images sit
 * between host code and host data, the x86-64 small-code-model window
 * (R_X86_64_PC32, +-2 GiB) breaks at link time (ld.lld, "Build and stage
 * PR test-runner", span ~2.235 GiB; master is just under the limit, so any
 * growth breaks the link). If they sit before .text AFTER the host sections,
 * they do not fix the span at all, because lld already places .rodata
 * before .text:
 *
 *   lld,   unanchored:        .rela.dyn .rodata .eh_frame [images] .text
 *   GNU ld, anchored on .text: .rela.dyn .init .plt [images] .text .rodata
 *
 * .rela.dyn precedes every host code and data section in both GNU ld and
 * lld, and a PIC shared core always has one, so INSERT AFTER .rela.dyn is
 * the common anchor:
 *
 *   lld,   anchored: .rela.dyn [images] .rodata .eh_frame .text
 *   GNU ld, anchored: .rela.dyn [images] .init .plt .text .fini .rodata
 *
 * The images land at the lowest addresses, before all host sections, inside
 * a read-only (never executable) PT_LOAD, and the host code<->data span is
 * a few hundred MiB. Every byte and every registration pointer is
 * preserved; the fragment only reorders named sections, so unknown or
 * future section names are untouched by ld/lld orphan placement rules and
 * nothing is dropped.
 *
 * The post-link reporter (cmake/CoreLinkLayout.py) verifies the layout, not
 * just the sizes: it fails at a 1.9 GiB host span, when an image lands in
 * an executable PT_LOAD, or when an image sits inside the host code<->data
 * window, and it prints the image segment flags on every link.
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
INSERT AFTER .rela.dyn;
