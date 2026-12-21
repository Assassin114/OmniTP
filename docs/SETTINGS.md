# Engine settings

<!-- Generated from terminal/data/settings-register.json by tools/settings_register.py --docs. Do not edit by hand; change the register. -->

The engine reads its settings from environment variables whose names start with `STRATA_`. The Terminal and the app choose what
your hardware needs, so most people never set one. This page lists the ones meant for people: switches that are off until you
turn them on, and switches that take a newer default back to the earlier behaviour. The other settings are for measuring and
debugging and are kept in `terminal/data/settings-register.json`.

A number or a word is set like any environment variable, for example `STRATA_KVA=1`. In the Terminal, `strata launch --set NAME=value`
puts it in the model's run configuration.

## Switches you can turn on (475)

Off unless you set them. The last column says where each one is described.

| Setting | Value | Applies to | Described in |
|---|---|---|---|
| `STRATA_ADAPT_FETCH_MIN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ADAPT_OVERLAP` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_AMD_COMMUNITY_TUNING` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_ARENA_FALLBACK_RESIDENT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ARENA_MMAP` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-03-community-2x-mi50/README.md) |
| `STRATA_ARENA_PIN_GIB` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md) |
| `STRATA_ARENA_RAM_WAIT_S` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ARGMAX_MULTI` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_ARGMAX_ROWS_SM70` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_ATTN_PRE75` | on / off | NVIDIA and AMD, Intel Arc | [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md), [README.md](bench-results/2026-10-04-rdna2-pre75-attention/README.md) |
| `STRATA_ATTN_PRE75_SLOTS` | number | NVIDIA and AMD | - |
| `STRATA_ATTN_RS` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_AUX_CPUS` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_AUX_STAGER` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md) |
| `STRATA_BATCH_DECODE_SHARE` | number | NVIDIA and AMD, Intel Arc | [BATCHING.md](BATCHING.md), [QWEN4_35B.md](QWEN4_35B.md) |
| `STRATA_BATCH_MTP` | on / off | NVIDIA and AMD, Intel Arc | [BATCHING.md](BATCHING.md) |
| `STRATA_BATCH_MTP_ATTN_SLOTS` | number | NVIDIA and AMD | - |
| `STRATA_BATCH_MTP_FUSED` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_QSA_STREAM_OPT` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_SIDE_MIXER` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_YIELD_CHUNKS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [QWEN4_35B.md](QWEN4_35B.md) |
| `STRATA_CACHE_DIR` | on / off | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_CACHE_MESSAGE_BOUNDARY` | number | NVIDIA and AMD, Intel Arc | [MESSAGE_BOUNDARY_CACHE.md](MESSAGE_BOUNDARY_CACHE.md), [PROMPT_CACHE_TAIL.md](PROMPT_CACHE_TAIL.md) |
| `STRATA_CKPT_ASYNC` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_CKPT_REREAD` | on / off | NVIDIA and AMD, Intel Arc | [KVA.md](KVA.md), [PROMPT_CACHE_TAIL.md](PROMPT_CACHE_TAIL.md) |
| `STRATA_CKPT_THREADS` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_CKPT_VRAM_SLOTS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_COALESCE_DIAG` | number | NVIDIA and AMD | - |
| `STRATA_COLD_OVERLAP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_COLD_TRACE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_COPY_ENGINE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_COPY_HIP_PRIO` | number | NVIDIA and AMD | - |
| `STRATA_CUDA_PEER_P2P` | number | NVIDIA and AMD | - |
| `STRATA_CUDA_PEER_PINNED` | number | NVIDIA and AMD | - |
| `STRATA_DBG_GDN` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_DENSE_F32` | number | NVIDIA | [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md), [OLDER_GPUS.md](OLDER_GPUS.md), [README.md](bench-results/2026-10-12-p40-sm61-kernels/README.md) |
| `STRATA_DENSE_I8_TC` | number | NVIDIA and AMD | - |
| `STRATA_DENSE_MMQ` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [prefill-ab.md](bench-results/2026-10-05-community-gfx1151/prefill-ab.md) |
| `STRATA_DENSE_XMX` | on / off | Intel Arc | - |
| `STRATA_DEQUANT_SIDE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_DETERMINISTIC` | on / off | NVIDIA and AMD | [DETERMINISTIC.md](DETERMINISTIC.md) |
| `STRATA_DF2_CAUSAL` | on / off | NVIDIA and AMD | - |
| `STRATA_DF2_GEMM_TC` | on / off | NVIDIA and AMD | - |
| `STRATA_DISJOINT_ADAPT` | number | NVIDIA and AMD, Intel Arc | [DISJOINT_EXPERT_CACHE.md](DISJOINT_EXPERT_CACHE.md), [README.md](bench-results/2026-10-09-community-rtx-5080-4060ti-0.1.41/README.md) |
| `STRATA_DMA_BATCH` | number | NVIDIA and AMD | [BATCHED_DMA.md](BATCHED_DMA.md), [DETAILS.md](DETAILS.md) |
| `STRATA_DOWN_WS` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_DUMP_FIRST_LOGITS` | on / off | NVIDIA and AMD, Intel Arc | [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md) |
| `STRATA_DUMP_MOE_INPUT` | text | NVIDIA and AMD | [NVFP4.md](NVFP4.md) |
| `STRATA_EMBED_VRAM` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_EXCHANGE_ROTATE` | on / off | NVIDIA and AMD, Intel Arc, CPU | [DETAILS.md](DETAILS.md), [EXCHANGE_ROTATION.md](EXCHANGE_ROTATION.md), [README.md](bench-results/2026-10-06-community-2x-rx-7900-gre/README.md) |
| `STRATA_EXPDEC_MINB` | number | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_EXPDEC_MINBLK` | number | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_EXPDEC_RB` | number | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_EXPERT_NIBBLE` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_EXPERT_NIBBLE_FMTS` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_NIBBLE_RECHECK` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_NIBBLE_SKIP` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_V2K` | on / off | NVIDIA and AMD, Intel Arc | [QUANTS.md](QUANTS.md), [QWEN36.md](QWEN36.md) |
| `STRATA_EXP_MODE` | number | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [OLDER_GPUS.md](OLDER_GPUS.md), [README.md](bench-results/2026-10-07-v100-decode-kernels/README.md) |
| `STRATA_F16_RANGE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-04-rdna2-fp16-prompt/README.md), [README.md](bench-results/2026-10-09-community-2x-rx-6900xt-0.1.41/README.md) |
| `STRATA_FETCH_THREADS` | number | NVIDIA and AMD, Intel Arc | [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_FILE_CACHE_OLD_RULE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_FILE_RELEASE` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-04-windows-mapped-release/README.md) |
| `STRATA_FILL_AHEAD` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_FS_SLOTS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_GDN_CHUNK` | number | NVIDIA and AMD | [GDN_CONTRACT.md](GDN_CONTRACT.md), [NVIDIA_V100.md](NVIDIA_V100.md), [RESULTS.md](bench-results/2026-10-02-gdn-chunk/RESULTS.md) |
| `STRATA_GDN_PIPELINE` | number | NVIDIA and AMD, Intel Arc | [GDN_CONTRACT.md](GDN_CONTRACT.md) |
| `STRATA_GDN_REC_HEADS` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GFX1030_EXP8` | text | AMD | - |
| `STRATA_GFX11_CHUNK` | on / off | AMD | - |
| `STRATA_GFX12_CHUNK` | text | AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX12_RING` | on / off | AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX906_ATTN_QUERY_SWIZZLE` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-08-gfx906-qsa-query-swizzle/README.md) |
| `STRATA_GFX906_ATTN_REDUCE12` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GRAPH_PRIO` | number | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_GR_DOWN_TG` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md) |
| `STRATA_GR_FUSED` | on / off | NVIDIA and AMD | - |
| `STRATA_GR_Q8_DOWN_MODE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_GR_Q8_UP_COLS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_GR_Q8_UP_MODE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_GR_RDNA` | on / off | NVIDIA and AMD | - |
| `STRATA_GR_SPLIT` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GR_V70` | number | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_HALO_SF4_TRUNK` | text | AMD | - |
| `STRATA_HANDOFF_PIPE` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_HC_PERSIST` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/README.md), [README.md](bench-results/2026-10-12-hc-persist-gfx1030/README.md) |
| `STRATA_HC_Q8_BF16TC` | number | NVIDIA and AMD | - |
| `STRATA_HC_Q8_TC` | number | NVIDIA and AMD | - |
| `STRATA_HC_REQ8` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_HEAD_HOST` | on / off | NVIDIA and AMD | - |
| `STRATA_HIPBLASLT_MOE_MIN_B` | number | AMD | - |
| `STRATA_HIPBLASLT_TUNING` | on / off | AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [AMD_HIP_PERFORMANCE.md](AMD_HIP_PERFORMANCE.md), [RADEON_780M.md](RADEON_780M.md) |
| `STRATA_HIPBLASLT_VERBOSE` | text | AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [METHOD-AND-DISCLOSURES.md](bench-results/2026-10-03-community-r9700-windows/METHOD-AND-DISCLOSURES.md), [README.md](bench-results/2026-10-03-community-r9700-windows/README.md) |
| `STRATA_HIP_ADAPT_KERNEL_COPY` | on / off | AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-07-rdna2-qsa-select-simt/README.md) |
| `STRATA_HIP_DYNAMIC_QUEUES` | on / off | NVIDIA and AMD | - |
| `STRATA_HIP_KV_FP8_SMALL` | on / off | AMD | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_HIP_RDNA2_MOE` | on / off | AMD | - |
| `STRATA_HIP_ROUTER_OLD` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HIP_WMMA_MIN_Q` | number | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HOST_CORE` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_HY4_FLASH_GRAPHS` | on / off | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PHASES` | on / off | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_VERIFY_PER_QUERY` | on / off | NVIDIA and AMD | - |
| `STRATA_HY4_RAM_GB` | number | NVIDIA and AMD | - |
| `STRATA_HY4_TAIL_SKIP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_VRAM_GB` | number | NVIDIA and AMD | - |
| `STRATA_I8_DBG` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_I8_DEFER` | on / off | NVIDIA and AMD | - |
| `STRATA_I8_GRF` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_I8_MT` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_I8_PASCAL_GRID` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_I8_WG` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_INK_5060TI_MACRO_BF16` | text | NVIDIA and AMD | - |
| `STRATA_INK_5090_DRAFTPOL_EXACT` | number | NVIDIA | - |
| `STRATA_INK_ATTN_PROBE` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_DUMP` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_DUMP_VISIT` | number | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_EVERY` | number | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_MAXREC` | number | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_MINCTX` | number | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_NEEDLE` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_B70_KERNELS` | text | Intel Arc | - |
| `STRATA_INK_B70_TURBO` | text | NVIDIA and AMD, Intel Arc | - |
| `STRATA_INK_DF2_RING_PLAN` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_DFLASH2_FORCE` | on / off | NVIDIA and AMD | [MODELS.md](MODELS.md) |
| `STRATA_INK_DYNAMIC_PINNED_MIB` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_INK_ELASTIC_1M` | text | NVIDIA and AMD | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_ELASTIC_COMPACT_MAX_CTX` | number | NVIDIA and AMD | - |
| `STRATA_INK_ELASTIC_DRAFT_HOST_PCT` | number | NVIDIA and AMD | - |
| `STRATA_INK_ELASTIC_HEAT` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_ELASTIC_HOST_GIB` | number | AMD | - |
| `STRATA_INK_FAST_KERNELS` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_INK_GGUF_DP4A` | on / off | Intel Arc | - |
| `STRATA_INK_INTELARC` | text | Intel Arc | [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_INK_INTELARC_BF16_SCONV` | on / off | Intel Arc | - |
| `STRATA_INK_INTELARC_BMG_FAST` | text | Intel Arc | - |
| `STRATA_INK_INTELARC_EXACT` | text | Intel Arc | - |
| `STRATA_INK_INTELARC_FP8_KV` | text | Intel Arc | - |
| `STRATA_INK_KV_FIRST` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_KV_FLOOR_MIB` | number | AMD | - |
| `STRATA_INK_KV_K8V4` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_KV_PREALLOC` | on / off | NVIDIA and AMD | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_INK_KV_RAM_MB` | number | NVIDIA and AMD | - |
| `STRATA_INK_KV_SSD_DIR` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_M1_DNPF` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_M5MAX` | on / off | Mac | - |
| `STRATA_INK_M5MAX_EXACT` | on / off | Mac | - |
| `STRATA_INK_MAX_PREFILL_CHUNK` | number | AMD | - |
| `STRATA_INK_NUMA` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_PREFILL_CAP` | number | NVIDIA and AMD | - |
| `STRATA_INK_R9700` | text | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_INK_R9700_ASYNC_CKPT` | text | AMD | - |
| `STRATA_INK_R9700_BSPEC_K` | text | AMD | - |
| `STRATA_INK_R9700_CAND` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_INK_R9700_CHUNK` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_INK_R9700_CODA_SF4` | text | AMD | - |
| `STRATA_INK_R9700_DF2_FAST` | on / off | AMD | - |
| `STRATA_INK_R9700_EXACT` | text | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_INK_R9700_EXACT_CHUNK` | on / off | AMD | - |
| `STRATA_INK_R9700_FIXED_SWA` | text | AMD | - |
| `STRATA_INK_R9700_FP8_BLASLT` | number | AMD | - |
| `STRATA_INK_R9700_FP8_DECODE` | text | AMD | - |
| `STRATA_INK_R9700_FP8_MOE` | text | AMD | - |
| `STRATA_INK_R9700_FP8_TAIL` | number | AMD | - |
| `STRATA_INK_R9700_FP8_TAPS` | on / off | AMD | - |
| `STRATA_INK_R9700_FP8_TRUNK` | text | AMD | - |
| `STRATA_INK_R9700_FUSED_ATTN` | text | AMD | - |
| `STRATA_INK_R9700_GQA4` | text | AMD | - |
| `STRATA_INK_R9700_GRAPH_WARM` | on / off | AMD | - |
| `STRATA_INK_R9700_INT4_SCREEN` | number | AMD | - |
| `STRATA_INK_R9700_KCOAL_MOE` | text | AMD | - |
| `STRATA_INK_R9700_NT_MALL` | text | AMD | - |
| `STRATA_INK_R9700_PREWARM` | text | AMD | - |
| `STRATA_INK_R9700_Q4_SCREEN` | on / off | AMD | - |
| `STRATA_INK_R9700_Q8_TRUNK` | text | AMD | - |
| `STRATA_INK_R9700_SPEC` | text | AMD | - |
| `STRATA_INK_R9700_TGRAPH_WARM` | on / off | AMD | - |
| `STRATA_INK_R9700_TREE_FP8_MOE` | text | AMD | - |
| `STRATA_INK_RAM_CAP_MB` | number | NVIDIA and AMD | - |
| `STRATA_INK_SLOT_CACHE_MIB` | number | NVIDIA and AMD | - |
| `STRATA_INK_SM120_BEAM` | number | NVIDIA | - |
| `STRATA_INK_SM120_BSPEC_KD` | number | NVIDIA and AMD | - |
| `STRATA_INK_SM120_C64_DRAFT_K` | number | NVIDIA | - |
| `STRATA_INK_SM120_C64_TAIL_MODE` | number | NVIDIA and AMD | - |
| `STRATA_INK_SM120_CHAIN2` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_SM120_CHAIN2_THR` | number | NVIDIA and AMD | - |
| `STRATA_INK_SM120_CHUNK` | number | NVIDIA and AMD | - |
| `STRATA_INK_SM120_EXACT` | text | NVIDIA | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_SM120_M1_TC` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_SM120_MACRO_BF16` | text | NVIDIA and AMD | - |
| `STRATA_INK_SM120_MAX_NODES` | number | NVIDIA | - |
| `STRATA_INK_SM120_MOE_FORCE` | on / off | NVIDIA | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_SM120_MX8_TO_SF4` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_SM120_PCIE_SHARE` | text | NVIDIA | - |
| `STRATA_INK_SM120_PF_MX8` | number | NVIDIA | - |
| `STRATA_INK_SM120_PLD` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_SM120_PLD_MAX_M` | number | NVIDIA | - |
| `STRATA_INK_SM120_SF4_TRUNK` | number | NVIDIA | - |
| `STRATA_INK_SM120_SPEC_COST` | text | NVIDIA | - |
| `STRATA_INK_SM120_SPEC_PLAIN` | text | NVIDIA | - |
| `STRATA_INK_STRIXHALO` | on / off | AMD | - |
| `STRATA_INK_STRIXHALO_ASYNC_CKPT` | text | AMD | - |
| `STRATA_INK_STRIXHALO_C64` | text | AMD | - |
| `STRATA_INK_STRIXHALO_C64_K` | number | AMD | - |
| `STRATA_INK_STRIXHALO_C64_SPEC` | text | AMD | - |
| `STRATA_INK_STRIXHALO_CHUNK` | number | AMD | - |
| `STRATA_INK_STRIXHALO_EXACT` | text | AMD | - |
| `STRATA_INK_STRIXHALO_FLUSH` | number | AMD | - |
| `STRATA_INK_STRIXHALO_FP8_KV_C64` | text | AMD | - |
| `STRATA_INK_STRIXHALO_NT` | on / off | AMD | - |
| `STRATA_INK_STRIXHALO_PASS0_PRUNE` | text | AMD | - |
| `STRATA_INK_STRIXHALO_PASS0_SURVIVE` | number | AMD | - |
| `STRATA_INK_STRIXHALO_PF_I8` | text | AMD | - |
| `STRATA_INK_STRIXHALO_PF_IU4` | text | AMD | - |
| `STRATA_INK_STRIXHALO_PLD` | text | AMD | - |
| `STRATA_INK_STRIXHALO_SAMPLED_TREE` | text | AMD | - |
| `STRATA_INK_STRIXHALO_SCREEN_U4` | text | AMD | - |
| `STRATA_INK_STRIXHALO_SF4_TAPS` | on / off | AMD | - |
| `STRATA_INK_STRIXHALO_SLAB` | text | AMD | - |
| `STRATA_INK_STRIXHALO_SWA_FUSED` | on / off | AMD | - |
| `STRATA_INK_STRIXHALO_TREE16` | text | AMD | - |
| `STRATA_INK_STRIXHALO_TRI_ENGINE` | text | AMD | - |
| `STRATA_INK_STRIXHALO_TRUNK_Q8` | text | AMD | - |
| `STRATA_INK_STRIXHALO_TURBO` | text | AMD | - |
| `STRATA_INK_STRIXHALO_ZEN5` | text | AMD | - |
| `STRATA_INK_TAIL_SKIP` | on / off | NVIDIA and AMD, Intel Arc | [INKLING_TURBO.md](INKLING_TURBO.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_INK_TC_ATTN_DEPTH` | on / off | NVIDIA and AMD | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_TC_ATTN_KV8` | on / off | NVIDIA and AMD | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_TC_ATTN_NBUF` | on / off | NVIDIA and AMD | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_TC_ATTN_SPLITS` | number | NVIDIA and AMD | - |
| `STRATA_INK_TOPUP_MAXB` | number | AMD | - |
| `STRATA_INK_TOPUP_MOE` | number | AMD | - |
| `STRATA_INK_VERIFY_SHARED_KV` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_VERIFY_SHARED_ROWS` | number | NVIDIA and AMD | - |
| `STRATA_IO_PF_AHEAD` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_GATE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_IO_PF_GATE_LO` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_GATE_USEFUL` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_STAGE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-code/README.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-ru/README.md) |
| `STRATA_IO_PF_THREADS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PREFETCH` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md), [RADEON_780M.md](RADEON_780M.md) |
| `STRATA_IO_PREFETCH_DEPTH` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IQ3S_MT1` | on / off | CPU | [DETAILS.md](DETAILS.md) |
| `STRATA_IQ3S_WIDE` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_IQ512_FUSED_MAX` | number | CPU | - |
| `STRATA_IQ_STAGE_GRID` | on / off | NVIDIA and AMD, Intel Arc | [GYRO.md](GYRO.md), [release-notes-0.2.2.md](release-notes-0.2.2.md), [README.md](bench-results/2026-10-04-community-rx-6800-windows/README.md) |
| `STRATA_IQ_STAGE_TABLES` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_KVA` | on / off | NVIDIA and AMD | [KVA.md](KVA.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_KVA_ANY_MODEL` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_CAPTURE` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_CAPTURE_FP32` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_GDN_NORM` | number | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_MIN_PROMPT` | number | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_MODE` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_ONLY` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_ORACLE` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_SKIP` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_SUFFIX` | number | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KV_GROW` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_KV_GROW_HOLD` | number | NVIDIA and AMD | - |
| `STRATA_KV_HOST_REGISTER` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_KV_PREFETCH` | number | NVIDIA and AMD, Intel Arc | [KV_PREFETCH.md](KV_PREFETCH.md), [README.md](bench-results/README.md), [README.md](bench-results/2026-10-06-community-rtx4090-opt-ins/README.md) |
| `STRATA_KV_ROT` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [SPLIT_SERVE.md](SPLIT_SERVE.md) |
| `STRATA_L32_KDA_SEQ` | number | Intel Arc | - |
| `STRATA_L32_MTP_ONLINE` | on / off | NVIDIA and AMD | - |
| `STRATA_L32_SEGMENTED` | on / off | NVIDIA and AMD | - |
| `STRATA_L32_SKIP_TAU` | number | NVIDIA and AMD | - |
| `STRATA_L3_PF` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_L3_PF_TOP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_LEND_MIRROR` | text | Intel Arc | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_LM_HIP` | on / off | AMD | - |
| `STRATA_LOGITS_DUMP` | on / off | NVIDIA and AMD, Intel Arc | [DETERMINISTIC.md](DETERMINISTIC.md), [KVA.md](KVA.md) |
| `STRATA_LOGPOS_TOPK` | number | NVIDIA and AMD, Intel Arc | [QUANTS.md](QUANTS.md), [UNSLOTH_Q4.md](UNSLOTH_Q4.md), [README.md](bench-results/2026-10-03-v100-prompt-attn/README.md) |
| `STRATA_LOOKUP_MAX_T` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_MEGAKERNEL` | number | NVIDIA and AMD | - |
| `STRATA_MEMORY_LIMIT_MIB` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_METAL_ARENA_GB` | number | Mac | [MAC.md](MAC.md), [README_MAC-Metal.md](hy4-flash/README_MAC-Metal.md) |
| `STRATA_METAL_CONTIG` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_EXP_CACHE_GB` | number | Mac | - |
| `STRATA_METAL_GYRO_TILES` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_KEEP_FREE_GB` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_KEEP_HOST_WEIGHTS` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_KPROF` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_LEAVE_SHARE` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_MTP_CHAIN` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_PROMPT` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_PROMPT_CHUNK` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_PROMPT_EXPERTS` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_SEG_FILL` | text | Mac | - |
| `STRATA_METAL_STREAM` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_TRACE` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_WIRE_ARENA` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_MIRROR_MIB` | number | Intel Arc | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md), [README.md](bench-results/2026-10-04-community-2x-arc-pro-b60/README.md) |
| `STRATA_MMQ_GROUP_SORT` | text | NVIDIA and AMD | - |
| `STRATA_MMVQ_IL_89` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_MMVQ_IL_PF` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md) |
| `STRATA_MMVQ_IL_ROWS` | on / off | NVIDIA and AMD | [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md) |
| `STRATA_MMVQ_WIDE_32` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_MTP_KEEP` | on / off | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_MTP_Q8_SM60` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_MTP_ROOM_MIN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_NIB_GU_PROTO` | number | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_NO_ARENA_THP` | on / off | NVIDIA and AMD, Intel Arc | [QWEN4_35B.md](QWEN4_35B.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [README.md](bench-results/2026-10-12-community-gfx1103/README.md) |
| `STRATA_NO_AVXVNNI` | number | CPU | [DETAILS.md](DETAILS.md) |
| `STRATA_NO_TQ_KERNELS` | number | CPU | [GYRO.md](GYRO.md) |
| `STRATA_NUMA_ARENA` | on / off | NVIDIA and AMD, CPU | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_NVFP4_DEC_SM120` | on / off | NVIDIA | - |
| `STRATA_OWNED_PRICE` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_PARK_ASYNC` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PARK_COPY_THREADS` | number | NVIDIA and AMD | - |
| `STRATA_PARK_HOST_MEMCPY` | on / off | NVIDIA and AMD | - |
| `STRATA_PARK_TRACE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PARK_VRAM_MIB` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PARTIAL_PIN` | number | NVIDIA and AMD, Intel Arc | [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_PARTIAL_PIN_GIB` | number | NVIDIA and AMD, Intel Arc | [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_PATTN_SM60` | number | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PA_V2T` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PCIE_AUTO_CANON` | on / off | NVIDIA and AMD | - |
| `STRATA_PCIE_FRAC_DEFAULT` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-20-0.2.1-idle-gpu/README.md) |
| `STRATA_PCIE_K_RULE` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PCIE_MIN1` | number | NVIDIA and AMD | [README.md](bench-results/2026-10-11-community-rtx3090-5600x-arena-pin-by-need/README.md) |
| `STRATA_PEER_AUTONOMOUS` | number | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PEER_AUTONOMOUS_FORCE` | on / off | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PEER_AUTONOMOUS_LOSSY` | on / off | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PEER_DIRECT_SIGNAL` | number | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PEER_HEAD_SPLIT` | text | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_PEER_NO_P2P` | number | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PENALTY_PROMPT` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_BATCH` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_DENSE_FP4` | number | NVIDIA and AMD | - |
| `STRATA_PF_DMA_PAGEABLE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PF_FUSED_F16` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_IQ2S` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_NATIVE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_NT` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_Q2N` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PF_FUSED_SM75` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_WS` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_GROUP_SCRATCH` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_HC_REGION` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_I8` | on / off | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_PF_MXFP8` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_CACHE_MIB` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_MIN_T` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_MOE` | number | NVIDIA and AMD | - |
| `STRATA_PF_P1A_FL3` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_P1A_L2` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_PEER_CPU` | number | NVIDIA and AMD | - |
| `STRATA_PF_SWITCH_MIN_T` | number | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [STRIX_HALO.md](STRIX_HALO.md), [README.md](bench-results/2026-10-09-community-4x-rx-7900-xt/README.md) |
| `STRATA_PF_WMMA` | on / off | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md), [README.md](bench-results/2026-10-07-v100-prompt-experts/README.md) |
| `STRATA_PF_WMMA2` | on / off | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_PIN_BY_NEED` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [DOCKER.md](DOCKER.md), [TERMINAL_LAUNCH.md](TERMINAL_LAUNCH.md) |
| `STRATA_PIN_GUARD` | number | NVIDIA and AMD | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_PIN_RESERVE_GIB` | number | NVIDIA and AMD | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_PIPED_CONCURRENT` | text | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [BATCHING.md](BATCHING.md), [QWEN4_35B.md](QWEN4_35B.md) |
| `STRATA_PIPED_CONCURRENT_PRIO` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_DECODE_MAX_MS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_DECODE_MIN_MS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_MTP` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PIPED_READ_PIECE` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPELINE_AUTO` | text | NVIDIA and AMD, Intel Arc | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PIPELINE_DEBUG` | on / off | NVIDIA and AMD, Intel Arc | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PIPE_ADAPT_EVERY` | text | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PIPE_BYIELD_NODRAIN` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PLE_COMPACT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PLE_COPY_STREAM` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_POOL_CORES` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_POOL_STATIC` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_ALWAYS_BORROW` | on / off | NVIDIA and AMD | - |
| `STRATA_PREFILL_AUTO_MAX` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_BORROW` | on / off | NVIDIA, AMD | [STRIX_HALO.md](STRIX_HALO.md), [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md) |
| `STRATA_PREFILL_CPU_SHARE_BATCH` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_CPU_SHARE_MAX` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_CPU_SHARE_NT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_DENSE_I8_TC` | number | NVIDIA and AMD | - |
| `STRATA_PREFILL_EQUAL` | text | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md) |
| `STRATA_PREFILL_FIRST` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PREFILL_HELP` | number | NVIDIA and AMD, Intel Arc | [BATCHING.md](BATCHING.md), [GYRO.md](GYRO.md), [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PREFILL_HELP_FRAC` | number | NVIDIA and AMD, Intel Arc | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PREFILL_HOST_PLAN` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_PREFILL_ISSUER` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_LAYER_MAJOR` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PREFILL_MMQ` | number | NVIDIA and AMD, Intel Arc | [AMD_HIP_PERFORMANCE.md](AMD_HIP_PERFORMANCE.md), [INTEL.md](INTEL.md), [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_PREFILL_PIPE` | number | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PREFILL_RAM_RESERVE_MIB` | on / off | NVIDIA and AMD | - |
| `STRATA_PREFILL_ROUTED_STREAM` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_ROUTED_STREAM_DEPTH` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_STREAM_ALL` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PRIMARY_DEVICE` | number | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PROMPT_ATTN_IMMA` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PROMPT_DIRECT` | on / off | NVIDIA and AMD | [QUANTS.md](QUANTS.md) |
| `STRATA_PW_WITH_BATCH` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_Q2_BITPLANE` | on / off | CPU | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-09-community-rtx-5060-ti-e5-2680-v4/README.md) |
| `STRATA_Q36_CKPT_EVERY` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_CKPT_N` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_FIXED_SLOTS` | on / off | NVIDIA and AMD | [QWEN36.md](QWEN36.md) |
| `STRATA_Q36_MTP_SAMPLED` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_FIXED` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_SWAPS` | number | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_SWAP_MIB` | number | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_SWAP_QUIET` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_READ_WINDOWS` | number | NVIDIA and AMD | [QWEN36.md](QWEN36.md) |
| `STRATA_Q36_VERIFY` | on / off | NVIDIA and AMD | [QWEN36.md](QWEN36.md) |
| `STRATA_Q6_PLANAR` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_Q8_GATHER_WIDE` | on / off | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_Q8_INPLACE` | on / off | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_Q8_INPLACE_MIN_OUT` | number | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_Q8_SM60` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_Q8_V70` | number | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_QSA_CLUSTER` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_QSA_SPLIT_ATTN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_RAM_ADAPT` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_RAM_KEEP_GIB` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_RDNA2_SGEMM` | number | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-04-rdna2-fp16-prompt/README.md) |
| `STRATA_RDNA_Q6K` | on / off | NVIDIA and AMD | - |
| `STRATA_RDNA_Q80_WMMA` | on / off | NVIDIA and AMD | - |
| `STRATA_RESIDENT_HEADROOM_GIB` | number | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_ROCBLAS_TUNING` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-05-rdna2-rocblas-table/README.md), [README.md](bench-results/2026-10-06-community-2x-rx-6900xt-0.1.40.1/README.md) |
| `STRATA_ROCBLAS_VERBOSE` | text | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-05-rdna2-rocblas-table/README.md) |
| `STRATA_ROUTE_PER_TOKEN` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_ROUTE_PRIOR` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_ROUTE_RESIDENT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ROUTE_RESIDENT_MTP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ROUTE_TAIL_RENORM` | text | NVIDIA and AMD | - |
| `STRATA_SCORES_HALVE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SCORES_THREAD_TRACE` | text | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-11-gfx1100-qsa-scores/README.md) |
| `STRATA_SELECT_LONG` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SELECT_LONG_AT` | number | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SELECT_SIMT` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SELECT_TWO_PASS_CHECK` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SELECT_TWO_PASS_MIN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SM120_PERF` | on / off | NVIDIA | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-12-03-community-rtx-5090-qwen4-35b-a3b/README.md) |
| `STRATA_SM121_PERF` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md) |
| `STRATA_SM70_TABLE` | number | NVIDIA and AMD | [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md), [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SM86_DOWN_WS` | number | NVIDIA and AMD | - |
| `STRATA_SPEC_COUPLED` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_FIXED` | on / off | NVIDIA and AMD | [DETERMINISTIC.md](DETERMINISTIC.md) |
| `STRATA_SPEC_FIXED_TABLE` | number | NVIDIA and AMD | - |
| `STRATA_SPEC_GUMBEL` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-code/README.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-ru/README.md) |
| `STRATA_SPEC_MIN_TEMP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_PROB` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_SPEC_PROB_GATE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_WATCH` | number | NVIDIA and AMD | [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_SPLIT_HEADROOM` | number | Intel Arc | [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_SPLIT_HEADROOM_TOL` | number | Intel Arc | [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_SPLIT_LINK_MIN` | text | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_MTP_BATCH` | text | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [MULTI_GPU.md](MULTI_GPU.md), [README.md](bench-results/2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md) |
| `STRATA_SPLIT_OVERLAP` | number | NVIDIA and AMD | [LOOPED_ADAPTER.md](LOOPED_ADAPTER.md), [MULTI_GPU.md](MULTI_GPU.md), [README.md](bench-results/2026-10-20-0.2.1-idle-gpu/README.md) |
| `STRATA_SPLIT_UNIFORM` | on / off | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_WAIT_MS` | number | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SSD_GBPS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_STAGER_SLEEP` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-code/README.md) |
| `STRATA_STAGER_SSD` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_STAGE_PIN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_STATE_HASH` | on / off | NVIDIA and AMD, Intel Arc | [SPLIT_SERVE.md](SPLIT_SERVE.md) |
| `STRATA_SYCL_BMG_EXPERT_WINDOW` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_GEMM_STAGE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_NO_XMX` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_TEST_BELL_SLEEP_US` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_TINY_CACHE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_TOPK_MULTI` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_TOPK_OLD` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_TQ_ISA` | on / off | CPU | [GYRO.md](GYRO.md) |
| `STRATA_UMA_COHERENT` | number | AMD | - |
| `STRATA_UMA_HEADROOM_GIB` | number | NVIDIA and AMD, Intel Arc | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_UNBUFFERED_LOAD` | on / off | NVIDIA and AMD, Intel Arc | [QUANTS.md](QUANTS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [README.md](bench-results/2026-10-01-community-rtx-5090-5950x/README.md) |
| `STRATA_VERIFY_ALL_SLOTS` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_VERIFY_EARLY_PLE_FLAG` | number | NVIDIA and AMD | [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_VERIFY_NO_HOST` | on / off | Intel Arc | [A770_SPEED_SPEC.md](A770_SPEED_SPEC.md), [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_VERIFY_TIMEOUT_S` | number | NVIDIA and AMD | - |
| `STRATA_VHEAD_BITPLANE` | number | NVIDIA and AMD | - |
| `STRATA_VOLTA_FOREVER` | text | NVIDIA and AMD | - |
| `STRATA_VRAM_FREE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_WATCHDOG_S` | text | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_WDDM_BUDGET` | number | AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |

## Switches that go back to earlier behaviour (197)

These behaviours are on by default. Setting the switch returns the earlier behaviour; the notes in the register say which
version made it the default.

| Setting | Value | Applies to | Named in the engine since | Described in |
|---|---|---|---|---|
| `STRATA_ADAPT_SIGNAL` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_ATTN_V3` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_BATCH_GROUPS_AUTO` | number | Intel Arc | v0.2.16 | - |
| `STRATA_BATCH_GROUPS_NV_SERIAL` | text | NVIDIA and AMD | v0.2.16 | [BATCHING.md](BATCHING.md), [release-notes-0.2.1.md](release-notes-0.2.1.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_BATCH_MTP_SERIAL` | on / off | NVIDIA and AMD | v0.2.16 | [BATCHING.md](BATCHING.md) |
| `STRATA_CONVERT_THREADS` | number | NVIDIA and AMD | v0.2.17 | - |
| `STRATA_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md) |
| `STRATA_DENSE_GEMM_ESIMD` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_DENSE_GEMM_PK` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_DEQUANT_WIDE` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_DF2_ATTN_TC` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_DF2_CTX_BATCH` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_DOT_X4` | text | CPU | v0.2.21 | - |
| `STRATA_EXPERT_I8` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_FILE_TIER_IDLE` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX1151_CHUNK` | text | AMD | v0.2.16 | [release-notes-0.2.3.md](release-notes-0.2.3.md), [STRIX_HALO.md](STRIX_HALO.md), [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md) |
| `STRATA_GFX1151_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.16 | [STRIX_HALO.md](STRIX_HALO.md), [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md) |
| `STRATA_GFX11_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_GFX11_EXP8` | text | AMD | v0.2.19 | - |
| `STRATA_GFX11_WMMA_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_GFX12_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX12_EXP8` | text | AMD | v0.2.20 | - |
| `STRATA_GR_V3` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-03-community-rx7900xtx-rocm102-nightly/README.md), [README.md](bench-results/2026-10-04-community-rx7900xtx-hipblaslt-100500/README.md) |
| `STRATA_HC_Q8_ALL_STAGES` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_HIPBLASLT` | number | AMD | v0.2.19 | - |
| `STRATA_HIP_CPU_SPLIT` | on / off | AMD | v0.2.21 | - |
| `STRATA_HIP_EXP8` | text | AMD | v0.2.20 | - |
| `STRATA_HIP_MAPPED_COHERENT` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_HIP_QUEUE_PRIME` | on / off | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [release-notes-0.2.1.md](release-notes-0.2.1.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_HIP_RDNA2_GEMM` | on / off | AMD | v0.2.23 | - |
| `STRATA_I8_SM70` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_IGPU_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_IGPU_PROMPT_SET` | on / off | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [RADEON_780M.md](RADEON_780M.md), [release-notes-0.2.1.md](release-notes-0.2.1.md) |
| `STRATA_IL_PAD` | number | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_INK_5090_DRAFTPOL` | text | NVIDIA | v0.2.24 | - |
| `STRATA_INK_5090_PF_ATOMIC` | on / off | NVIDIA and AMD | v0.2.24 | - |
| `STRATA_INK_B70_OFF` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_CHUNK_AUTO` | number | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_DF2_NO_Q4_SCREEN` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_ELASTIC_COMPACT` | text | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_INK_ELASTIC_EXPERTS` | on / off | NVIDIA and AMD | v0.2.25 | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_INK_ELASTIC_MACRO_HOST` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_INK_ELASTIC_MULTI` | on / off | AMD | v0.2.25 | - |
| `STRATA_INK_ELASTIC_STAGE` | on / off | AMD | v0.2.25 | - |
| `STRATA_INK_EXACT_GRAPH` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_EXACT_ROWS` | on / off | AMD | v0.2.21 | - |
| `STRATA_INK_GGUF_CHUNK256` | on / off | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_GGUF_COMPACT` | on / off | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_GGUF_SPEC` | on / off | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_INTELARC_NO_Q8_UNEMBED` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_IQ4NL_TC` | on / off | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_IQ_TC` | on / off | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_IQ_TC_MASK` | number | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_KEEP_MAPPED_PAGES` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_KV_VMM` | on / off | NVIDIA and AMD | v0.2.24 | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_INK_LANE_PROBE_OLD` | on / off | NVIDIA and AMD | v0.2.25 | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_INK_MOE_V1` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_NO_B70_DEFAULTS` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_B70_KERNELS` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_CAND` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_NO_DF2_XMX_SCR` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_EXACT_XMX` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_EXACT_XMX_ATTN` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_GGUF_DP4A` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_GRAPH_WARMUP` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_PLD` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_Q8_XMX` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_QUEST` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_SG32_MOE` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_SPEC_TREE` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_TURBO_CODA_SF4` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_XMX_ATTN` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_XMX_SPLITK` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_OOM_RETRY` | number | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_PF_TILE` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_PIN_GB` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_PREFILL_MIN_SLOT` | number | NVIDIA and AMD | v0.2.24 | - |
| `STRATA_INK_PROMOTE_ASYNC` | text | AMD | v0.2.21 | - |
| `STRATA_INK_Q80_TC` | number | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_Q8_0_DENSE` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_RTX5060TI` | text | NVIDIA | v0.2.23 | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_RTX5060TI_EXACT` | text | NVIDIA | v0.2.23 | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_RTX5090` | text | NVIDIA | v0.2.23 | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_RTX5090_EXACT` | text | NVIDIA | v0.2.23 | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_SM120_PF` | number | NVIDIA | v0.2.21 | - |
| `STRATA_INK_SM120_PFQ` | on / off | NVIDIA | v0.2.23 | - |
| `STRATA_INK_SPLIT` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_TC_ATTN_DEFAULT` | on / off | NVIDIA and AMD | - | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_TIER` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_VRAM_GUARD` | on / off | NVIDIA and AMD | v0.2.25 | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_IQ_MT_MIN` | on / off | NVIDIA and AMD, CPU | v0.2.16 | [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_KEEP_MAPPING` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_KV_HOST_DMA` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_L32_BIGSLOTS` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_BUFFERED` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_GATE_ROWS` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_LAZY_KV` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_MLA_EXPANDED` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_MLA_EXP_MODE` | number | Intel Arc | v0.2.25 | - |
| `STRATA_L32_MLA_FD_ORIG` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_L32_MTP_FLOOR` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_MTP_GROUPED` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_MTP_PLAIN` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_MTP_POOL` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_PF_VERIFY` | number | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_PRELOAD` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_SPAN_HINT` | number | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_SPEC_SPAN` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_TIER_GROUPED_OFF` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_W2_PACK` | number | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_MEM_CREDIT_INACTIVE` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_METAL_LDB` | on / off | Mac | v0.2.16 | - |
| `STRATA_METAL_MTP_OVERLAP` | on / off | Mac | v0.2.16 | - |
| `STRATA_METAL_MTP_Q8` | on / off | Mac | v0.2.16 | [MAC.md](MAC.md) |
| `STRATA_METAL_WRAP_PLE` | on / off | Mac | v0.2.16 | - |
| `STRATA_MLA_MMA` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_MMVQ_A2` | number | Intel Arc | v0.2.16 | [INTEL.md](INTEL.md) |
| `STRATA_MMVQ_IL` | on / off | NVIDIA and AMD | v0.2.16 | [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md), [OLDER_GPUS.md](OLDER_GPUS.md), [README.md](bench-results/2026-10-07-v100-decode-kernels/README.md) |
| `STRATA_MMVQ_IL_SM80` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_MTP_BATCH_F16` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_MTP_BATCH_RING` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_NAN_GUARD` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_NO_DOT_X4` | on / off | CPU | v0.2.20 | - |
| `STRATA_NO_IQ512` | on / off | CPU | v0.2.16 | - |
| `STRATA_NO_KQ512` | on / off | CPU | v0.2.17 | [DETAILS.md](DETAILS.md) |
| `STRATA_NUMA_CARD` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_NUMA_POOL` | on / off | NVIDIA and AMD, CPU | v0.2.16 | [DETAILS.md](DETAILS.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_NUMA_SPLIT` | text | NVIDIA and AMD, CPU | v0.2.16 | [DETAILS.md](DETAILS.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_NV_CHUNK` | on / off | NVIDIA | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_IQ2X` | text | AMD | v0.2.16 | - |
| `STRATA_PF_FUSED_KQ` | text | NVIDIA and AMD | v0.2.16 | [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md), [QUANTS.md](QUANTS.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_PF_FUSED_Q50` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_FUSED_SM75_IQ` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_FUSED_SM75_KQ` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_P1A_PLAIN` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_PF_PLAIN_FLOOR` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_SHARE_OWN` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_SMALL_FUSED` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_STAGED_FO` | on / off | NVIDIA and AMD | v0.2.16 | [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_PF_W16_CACHE_MIB` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_XMX` | text | Intel Arc | v0.2.16 | [INTEL.md](INTEL.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_PIPELINE_ADAPT_ASYNC` | number | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PLE_AUTO_MMAP` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_CPU_SHARE_AUTO` | text | NVIDIA and AMD | v0.2.17 | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_LOAN_WALK` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PREFILL_STREAM_MIN` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [STRIX_HALO.md](STRIX_HALO.md), [README.md](bench-results/2026-10-09-community-strix-halo-laptop-70w/README.md) |
| `STRATA_PREFILL_TAIL_LOAN` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PROMPT_ATTN_ESIMD` | number | Intel Arc | v0.2.16 | - |
| `STRATA_PROMPT_ATTN_OLD` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md), [README.md](bench-results/2026-10-03-v100-prompt-attn/README.md) |
| `STRATA_Q2_WARP` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_Q36_CHUNK` | number | NVIDIA and AMD | v0.2.16 | [QWEN36.md](QWEN36.md) |
| `STRATA_Q36_KEEP_STAGING` | on / off | NVIDIA and AMD | v0.2.17 | - |
| `STRATA_Q4_ATTN_EAGER` | on / off | NVIDIA and AMD | - | - |
| `STRATA_Q4_GRAPH` | on / off | NVIDIA and AMD | - | - |
| `STRATA_Q4_HIP_NO_CHUNK` | on / off | AMD | - | - |
| `STRATA_Q4_NOFUSE` | on / off | NVIDIA and AMD | - | - |
| `STRATA_Q4_NO_CHUNK` | on / off | NVIDIA and AMD | - | - |
| `STRATA_Q4_NO_PACK` | on / off | NVIDIA and AMD | - | - |
| `STRATA_Q4_ONE_STREAM` | on / off | NVIDIA and AMD | - | - |
| `STRATA_Q4_OPT` | on / off | NVIDIA and AMD | - | - |
| `STRATA_Q4_TC_MIN_N` | number | NVIDIA and AMD | - | - |
| `STRATA_QFUSE_HC_LOCAL` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_QSA_EARLY_EXIT` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_QSA_FUSE_NR` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_RDNA_KQ_ALL` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_REMOTE_SPIN` | on / off | NVIDIA, AMD, Intel Arc | v0.2.16 | - |
| `STRATA_RESIDENT_PIN` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [DETAILS.md](DETAILS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_RING_BYTES` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-04-community-rtx-4080s-iq3s/README.md), [README.md](bench-results/2026-10-04-community-rx-6800-windows/README.md) |
| `STRATA_S2_SWIGLU_Q8` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_SCORES_THREAD` | number | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SELECT_OLD` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_SM60_TABLE` | number | NVIDIA and AMD | v0.2.16 | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SM70_PERF` | text | NVIDIA and AMD | v0.2.20 | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SM75_PERF` | text | NVIDIA | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_SPLIT_CHUNK16K` | number | NVIDIA and AMD | v0.2.16 | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_FEWER_PCT` | number | NVIDIA and AMD | v0.2.21 | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_LEND_RESERVE` | on / off | NVIDIA and AMD | v0.2.22 | [DETAILS.md](DETAILS.md) |
| `STRATA_SPLIT_OWN` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [MULTI_GPU.md](MULTI_GPU.md), [README.md](bench-results/2026-10-02-community-2x5060ti/README.md), [README.md](bench-results/2026-10-06-community-2x-rx-7900-gre/README.md) |
| `STRATA_SWITCH_POINT` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_SYCL_BF16_DET` | number | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_BMG_ROUTED_EXPERTS` | on / off | Intel Arc | v0.2.20 | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_GDN_PREFILL_REG_QK` | on / off | Intel Arc | v0.2.16 | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_IQ4_LOOKUP` | number | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_IQ4_PAIR_REUSE` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_IQ4_Q8_SPLIT` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_Q2_WORD_EXPAND` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_QSA_CHUNK_DOWN` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_QSA_VALUE8_K8_VEC` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_TOPK_SAMPLE` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_TOPK_SPLIT` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_TOPK_STREAM` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_TQ_STAGE` | on / off | NVIDIA and AMD | v0.2.16 | [GYRO.md](GYRO.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_UMA` | on / off | Intel Arc | v0.2.20 | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_UMA_PIN_CAP` | on / off | AMD | v0.2.16 | [BATCHING.md](BATCHING.md) |
| `STRATA_UMA_RESERVE_GIB` | on / off | NVIDIA and AMD | v0.2.16 | [release-notes-0.2.2.md](release-notes-0.2.2.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_WDDM_SHARED_RESERVE_MIB` | number | NVIDIA and AMD | v0.2.17 | - |
| `STRATA_XN_F16` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |

## Ling-3.2-Air options (29)

These are command-line options and variables of `strata launch` and setup, not engine variables. Nothing here is on unless you ask,
except the thinking default (off) and the memory tier (chosen for your computer when you say `auto`).

| Option | What it does | Kind | Status |
|---|---|---|---|
| `--thinking on/off` | whether Ling-3.2-Air thinks before it answers (reasoning_content); off by default, a request can ask the other way. Goes to the run config key `thinking`, not to the engine | launcher-flag | opt-in |
| `--tier auto/A/B/C` | where the experts live: auto lets Strata choose from video memory, RAM and disk (the engine's planner, strata_control/ling32_fit.py); A all in video memory, B card + RAM, C card + RAM + SSD | launcher-flag | default |
| `--vram-budget-gib N` | use at most N GiB of the card for the engine (default: what is free less 600 MiB) | launcher-flag | opt-in |
| `--ram-budget-gib N` | let the engine hold at most N GiB of RAM (default: the available RAM less 6 GiB) | launcher-flag | opt-in |
| `--turbo-ssd` | faster, may change answers: in tier C the engine skips a cold expert read from the SSD once memory covers enough of the routing weight; off unless asked | launcher-flag | opt-in |
| `--cpu-coexec N` | N CPU threads work on the experts that are not on the card; answers stay identical; off unless asked | launcher-flag | opt-in |
| `--expert-skip LEVEL` | Ling-3.2-Air expert skip: medium = the engine's --skip-tau 0.05, faster (about +9 to 10 % on a 3090) and slightly less exact (about 1 word in 60 differs); offered on every Ling engine except the Mac's (measured: +9 to 10 % on a 3090 on Linux in tier B, +9 to 11 % on an RTX 5070 12 GB on Windows in tier C); off unless asked; written into the saved run config as `--skip-tau 0.05` only when on; the desktop app's Ling panel (Models page and the model's settings) has the same choice, Expert skip Off / Medium, and writes the same pair | launcher-flag | opt-in |
| `--expert-skip LEVEL (setup)` | Ling-3.2-Air expert skip: medium = the engine's --skip-tau 0.05, faster (about +9 to 10 % on a 3090) and slightly less exact (about 1 word in 60 differs); offered on every Ling engine except the Mac's (measured: +9 to 10 % on a 3090 on Linux in tier B, +9 to 11 % on an RTX 5070 12 GB on Windows in tier C); off unless asked; written into the saved run config as `--skip-tau 0.05` only when on | setup-flag | opt-in |
| `--tier / --vram-budget-gib / --ram-budget-gib / --turbo-ssd / --cpu-coexec / --thinking` | the same options for setup.py (the first install writes them into the run config) | setup-flag | opt-in |
| `--tier vram/hybrid/nvme` | the engine's own words for tiers A / B / C (strata-ling32 --tier); passed only when the person chose one | engine-flag | default |
| `--vram-budget-gib / --ram-budget-gib / --turbo-ssd / --cpu-coexec` | passed to strata-ling32 only when given | engine-flag | opt-in |
| `--map-experts` | maps the model file in place on a unified-memory PC that holds all of it (DGX Spark, Strix Halo): later starts take seconds | engine-flag | default |
| `--tc 16 --tc-moe 128 --graph --mla-kernel simt` | the NVIDIA (CUDA) fast path, passed explicitly so a start never depends on an engine default that may move; the engine drops --tc-moe and --graph itself in tiers B and C. AMD and Mac engines get their own sets (the next entries) | engine-flag | default |
| `STRATA_LING32_SOURCE` | a base URL that holds the Ling-3.2-Air files (a model held as parts: parts+<base>; the model is not published; nothing is built in) | env | opt-in |
| `STRATA_LING32_SHOW` | 1 lists Ling-3.2-Air in the model list without a source or a file (the tests use it); the release itself is the one word released in data/ling32-sources.json | env | research |
| `--vision on/off/gpu/cpu` | pictures: on by default (the Vision shard Ling-3.2-Air-Vision.strata, 869 MB, is in the download set); off leaves the shard out; gpu / cpu name the picture encoder's device (the engine's --vision-device). A card of 24 GB or more reads on the card (about 1.6 GiB of its memory, freed when idle), a smaller one on the processor (about 1 GiB of RAM) | launcher-flag | default |
| `--vision FILE` | the Vision shard the engine reads pictures with; setup writes it, serve takes it out when the engine does not say images=1 | engine-flag | default |
| `--vision-device auto/cpu/gpu` | where the picture encoder runs (auto: the card from 24 GiB of device memory, the processor below); written only when --vision gpu/cpu is given | engine-flag | opt-in |
| `--vision-max-pixels N` | big pictures are downscaled to about 1 megapixel (~1000 embeddings) on CPU-encoder backends: the CPU encoder's cost grows with the patches squared (a full-HD photo ~24 s, a 12 MP photo up to ~85 s on an M5 Max; 1 MP ~6 s). Setup writes it for the planned CPU encoder and serve adds it for SYCL and --vision-device cpu (or when the engine's --info --kv line says vision=cpu); a value the person gives wins. The Mac engine encodes on the GPU now (a full-HD photo 2 s instead of 22 s), so the Mac has no cap | engine-flag | default |
| `--probe-cap` | asked once by setup on a Windows integrated GPU (Strix Halo): the engine allocates 1 GiB pieces until the driver refuses and frees them (a few seconds); the answer, gpu_alloc_cap_gib, is the cap the plan follows (card budget = min(free, cap - 4 GiB), RAM tier = available RAM - 9.5 GiB) | engine-flag | default |
| `--mtp auto/on/off` | the MTP sidecar (Ling-3.2-Air-MTP.strata, in the default download set, MIT): the model's own multi-token-prediction layer drafts several tokens per step and the model checks them in one pass, so the answers are the same. auto (the default): the ENGINE decides at start whether the sidecar pays here (`--mtp-auto`): loaded when the whole model is on the card or in one memory pool, never in tier C, and in tier B only over a host-to-device link of 32 GB/s or more (it measures the link); the status line says which it chose. EXCEPT on a discrete card of 12 GB or less, where the file takes room the expert pool needs: off by default there, not downloaded, not counted by the planner. `--mtp on` forces it, `--mtp off` always turns it off | launcher-flag | default |
| `ling32_mtp (run config key)` | the sidecar's path in the run config; serve makes `--mtp FILE` (forced) or `--mtp-auto FILE` (the engine decides) plus `--spec mtp --spec-adaptive` from it at the start. Not kept in the arguments, because Control reads `--mtp <folder>` as Flash-Next's draft layer | launcher-flag | default |
| `ling32_mtp_mode (run config key)` | the word next to the sidecar's path: `auto` (the engine decides at start) or `on` (forced); no path = off | launcher-flag | default |
| `ling32_plan_tier (run config key)` | the tier the launcher's plan gave: what `auto` does with an engine that cannot decide by itself (no mtp_auto=1 in its --info --kv line): the sidecar only in tier A or on one memory pool | launcher-flag | opt-in |
| `ling32_spec_block (run config key)` | a ceiling for the adaptive K (the engine's default, the one measured, is 4) | launcher-flag | opt-in |
| `--mtp FILE --spec mtp --spec-adaptive [--spec-block K]` | the engine's flags for the sidecar, written by serve at the start only when the file is there and the engine says mtp=1 in `--info FILE --kv`; INFO then says spec=mtp, STAT carries spec_accept, tok_per_verify and spec_k | engine-flag | default |
| `--mtp-auto FILE --spec mtp --spec-adaptive` | the engine decides about the sidecar after its memory plan: tier A or one memory pool loads it, tier C never, tier B only over a measured host-to-device link of 32 GB/s or more (`tier store: host-to-device link moved N GB/s`); written by serve only when the engine says mtp_auto=1 in `--info FILE --kv`; the serve INFO line then carries h2d_gbps and spec=off/mtp | engine-flag | default |
| `--graph (AMD fast path)` | the AMD (HIP, Windows and Linux) engine gets only --graph besides --ctx and --chunk: the NVIDIA-tuned --tc / --tc-moe / --mla-kernel are not repeated, the engine's own choice for AMD is the measured one | engine-flag | default |
| `--mtp FILE --spec mtp (Mac)` | the Metal engine takes the MTP sidecar like the CUDA and HIP ones since its command line was aligned (L32-METAL f9fbc1d186): --mtp FILE --spec mtp --spec-adaptive, only when its --info FILE --kv says mtp=1; a Mac keeps the whole model in memory: no tiers, no pictures | engine-flag | default |


## Qwen4-35B-A3B options (19)

These are command-line options and variables of `strata launch` and setup, not engine variables. Nothing here is on unless you ask,
except the build and the PLE table (chosen for your computer), pictures and the MTP sidecar (on by default; `--mtp off` and `--vision off` leave them out).
The engine flags named here are provisional until the engine's own list is final.

| Option | What it does | Kind | Status |
|---|---|---|---|
| `--effort off/low/high/xhigh` | how hard Qwen4-35B-A3B thinks before it answers (reasoning_content): high is the model's own default; low and xhigh think less and more, off answers at once. Goes to the run config key `effort` and, through qwen4_family.EFFORT_TEMPLATE_VALUE, to the config's reasoning_effort (the level of requests that name none; a request's own level wins). Not an engine flag | launcher-flag | default |
| `--thinking on/off` | for Qwen4-35B-A3B the older on / off word for --effort: on is high, off is off (strata_control/qwen4_family.py effort_of) | launcher-flag | default |
| `--loop on/off` | COMING SOON (not in this release: Loop stays off per model source and graphics-card make until the engine support lands, qwen4_family.LOOP_READY). Qwen4-35B-A3B Loop adapter (2 steps): Looped transformer loops over each word twice. Performance will be slower but the quality of response will be higher with much less thinking (the Loop file is strata_dual_coda_loop_v1 with bypass_effort_off: no effect while Effort is Off). Strata's own builds only. On downloads the Loop file (Qwen4-35B-A3B-Loop.safetensors, 147 MB) and counts it in the memory plan; off leaves it out of the download and the plan | launcher-flag | opt-in |
| `--ple q4/q8` | the PLE n-gram table of Qwen4-35B-A3B: Q4 (Qwen4-35B-A3B-PLE-Q4.gguf, 11.5 GB) or Q8_0 (21.8 GB, more exact). Nothing said: the fit rule of strata_control/qwen4_fit.py (Q8_0 only when the RAM also holds it) | launcher-flag | default |
| `--model Compact/Balanced/Ultra/UD-Q4_K_XL` | the build of Qwen4-35B-A3B: Compact for a 12 to 16 GB card, Balanced for 24 GB, Ultra for 32 GB or more (qwen4_fit.VRAM_BUILDS, one table; a Mac or Spark pool takes the biggest that fits); the fourth build UD-Q4_K_XL is Unsloth's GGUF (community-supported, the same engine, shard 2 holds the PLE table so --ple is not used), listed next to the three and never recommended by the rule | launcher-flag | default |
| `--mtp auto/on/off` | the MTP sidecar of Qwen4-35B-A3B (Qwen4-35B-A3B-MTP.strata, 375 MB, in the default download set): the model's own multi-token-prediction layer drafts several tokens per step and the model checks them in one pass, so the answers are the same. auto (the default) lets the engine decide at start, on forces it, off leaves it out | launcher-flag | default |
| `--vision on/off/gpu/cpu` | pictures for Qwen4-35B-A3B: on by default (the Vision shard Qwen4-35B-A3B-Vision.strata, 893 MB, is in the download set); off leaves the shard out. Only on an engine that says images=1 (serve starts without the reader and says so otherwise) | launcher-flag | default |
| `--vision FILE` | the Vision shard of Qwen4-35B-A3B the engine reads pictures with (flag name in qwen4_family.ENGINE_FILE_FLAGS, provisional until Q4-CORE's CORE-API.md); serve takes it out when the engine does not say images=1 | engine-flag | default |
| `--native FILE --ple-gguf FILE (engine)` | how the engine is handed the Qwen4-35B-A3B model (.strata) and its PLE table (.gguf): one table, qwen4_family.ENGINE_FILE_FLAGS, provisional until Q4-CORE's CORE-API.md | engine-flag | default |
| `--loop-adapter FILE --loop-passes 2 --loop-coda universal/compact (engine)` | Per model source and graphics-card make (qwen4_family.LOOP_READY: Strata builds on NVIDIA, AMD and Mac; the Unsloth UD-Q4_K_XL build on NVIDIA and Mac, coming on AMD). The Loop file, 2 passes and the coda (compact only for the Compact build, universal for Balanced, Ultra and UD-Q4_K_XL), never --loop-direct-t1 (the server's own option, made from the config key), made from the run config key `qwen4_loop` at the start (only when Loop is on; off passes nothing) | engine-flag | opt-in |
| `STRATA_QWEN4_SOURCE` | a base URL that holds the Qwen4-35B-A3B files (a source set by hand comes first; the shipped list is the public Hugging Face repo, `released` is true in data/qwen4-sources.json since 0.2.26) | env | opt-in |
| `STRATA_QWEN4_SHOW` | 1 lists Qwen4-35B-A3B in the model list without a source or a file (the tests and the owner use it); the release itself is the one word released in data/qwen4-sources.json | env | research |
| `qwen4_mtp (run config key)` | the sidecar's path in the run config; serve makes the engine's MTP flags from it at the start (qwen4_family.mtp_engine_args). Not kept in the arguments, because Control reads `--mtp <folder>` as Flash-Next's draft layer | launcher-flag | default |
| `qwen4_mtp_mode (run config key)` | the word next to the sidecar's path: auto (also when absent) or on (forced); no path = off | launcher-flag | default |
| `qwen4_loop (run config key)` | Counts where qwen4_family.LOOP_READY says so (the Unsloth UD-Q4_K_XL build: NVIDIA and Mac; coming on AMD). The Loop file's path in the run config, present only when Loop is on; serve makes `--loop-adapter FILE --loop-passes 2 --loop-coda C` from it (the UD-Q4_K_XL build also starts without the draft layer while Loop is on; the server bypasses the Loop for Effort Off itself) at the start | launcher-flag | opt-in |
| `effort (run config key)` | the thinking effort of Qwen4-35B-A3B (off / low / high / xhigh) the launcher writes next to the plain `thinking` switch; serve turns it into the config's reasoning_effort | launcher-flag | default |
| `--effort off/low/high/xhigh (setup)` | setup's thinking effort of Qwen4-35B-A3B: written to the run config key `effort` (and the plain `thinking` switch beside it); the launcher's --effort is the same setting | setup-flag | default |
| `--loop on/off (setup)` | Counts where qwen4_family.LOOP_READY says so (the Unsloth UD-Q4_K_XL build: NVIDIA and Mac; coming on AMD). setup's Loop choice for Qwen4-35B-A3B: on fetches Qwen4-35B-A3B-Loop.safetensors (147 MB) and writes the run config key `qwen4_loop` and the engine's loop flags (--loop-adapter, --loop-passes, --loop-coda); off (the default) fetches and writes nothing | setup-flag | opt-in |
| `--ple q4/q8 (setup)` | setup's PLE table choice for Qwen4-35B-A3B (the same setting as the launcher's --ple) | setup-flag | default |

## OmniTP 模型加载、预填充、解码与显存设置（171）

| 环境变量 | 默认值 | 可选值 | 作用 |
|---|---|---|---|
| `FNX_SINGLE_PASS_LOAD` | `1` | 0 / 1 | 一次算出专家池预算，确定分配后再用异步 DMA 上传。设为 0 恢复旧加载方式。 |
| `FNX_PIN_SLAB_MIB` | `2048` | 0–262144（MiB） | 每张卡按需锁定路由专家内存时的目标块大小。设为 0 则逐次分配。 |
| `FNX_HOST_Q8S_CONVERT` | `1` | 0 / 1 | 在主机将稠密 Q8_0 权重直接转为 Q8S，再上传一次。设为 0 关闭。 |
| `FNX_CONVERT_CHUNK_KIB` | `64` | 0 或正整数（KiB），超过 1048576 按 1048576 处理 | 按 L1 缓存分块转换张量，在支持的处理器上使用 AVX2 和 F16C。设为 0 使用整张量标量转换。 |
| `FNX_CONVERT_THREADS` | `auto` | auto / 0 / 1–256 | 并发转换线程数。auto 最多使用 32 个线程，0 恢复旧调度（最多 8 个线程）。未设置时兼容 STRATA_CONVERT_THREADS。 |
| `FNX_PF_STAGE_BORROW` | `1` | 0 / 1 | 预填充时借用动态池中的冷专家槽位，结束后归还。设为 0 使用独立的双缓冲。 |
| `FNX_PF_STAGE_TRIM_LAST` | `1` | 0 / 1 | 暂存容量统计和搬运跳过最后一层。设为 0 包含最后一层。 |
| `FNX_PF_SHORT_STAGE` | `1` | 0 / 1 | 默认从 64 词开始暂存，短于 1024 词时只搬运命中的专家。设为 0 恢复 2048 词门槛。 |
| `FNX_PF_STAGE_ROWS` | `64 / 2048` | >= 0 | 暂存门槛（词元数）。FNX_PF_SHORT_STAGE=1 时默认 64，否则默认 2048。低于门槛时原位读取专家。 |
| `FNX_KV_EXPAND_RESERVE_MIB` | `未设置` | 0–65536（MiB） | 仅在关闭动态池且显式设置时，按此预留量计算可扩展的 KV 页数。 |
| `FNX_PF_ARENA_ROWS` | `4096` | 4096 / 8192 / 16384 | Flash-Next 自动分块时可借用专家槽位争取的每轮行数。可腾出至少 8 GiB 且满上下文预算允许时才尝试扩展。改变分块可能改变输出。 |
| `FNX_PF_SINGLE_4K` | `0` | 0 / 1 | Flash-Next 自动分块允许 4096 行单块（每卡 1034 MiB）。Q2_0 动态池首次加载前，满窗预算允许时可为此腾出专家槽位。 |
| `FNX_Q2_DYNAMIC_RAM` | `0` | 0 / 1 | Flash-Next 未显式指定专家内存量时，按可用显存和预填充预算估算转入内存的专家量。 |
| `FNX_PF_FILTER_UNHIT` | `0` | 0 / 1 | Flash-Next 暂存冷专家时按当前分块的路由计数跳过未命中的专家。 |
| `FNX_PF_CPU_COLD_MAX_K` | `0` | 0 / auto / -1 / 1–64（128 行构建可到 128） | Flash-Next 在支持的 CUDA 构建中按专家命中次数上限分配预填充给 CPU。0 关闭，auto 或 -1 按量化类型选择，不改变解码设置。分流随缓存变化，重复请求的输出可能不同。 |
| `FNX_PF_STAGE_MIB` | `借用 512，独立 384` | 0–16384（MiB）或 auto（仅 Flash-Next） | 每卡有两份专家暂存区。设为 auto 时，Flash-Next 借槽余量充足可放宽到每份 1024 MiB。数值固定上限，0 关闭暂存。 |
| `FNX_PF_STAGE_SLICE_MIB` | `4` | 0–4096（MiB） | 每次向显卡搬运专家数据的分片上限。设为 0 不限制分片大小。 |
| `FNX_PF_STREAM_PRIO` | `1` | 0 / 1 | 在 CUDA 上提高通信流优先级。设为 0 使用普通优先级。 |
| `FNX_PF_STAGE_STAGGER` | `HostRing 且启用流优先级时为 1，否则为 0` | 0 / 1 | 将下一层的专家搬运分成两批错开提交。 |
| `FNX_Q4_PF_ARENA` | `1` | 0 / 1 | Qwen4 自动选择预填充参数时，允许动态池移出冷专家以容纳一轮 4096 词。 |
| `FNX_ARENA_STEP_MIB` | `64` | 0–65536（MiB） | 显存不足时，在缺口之外额外腾出的空间。单次上传规划首轮至少留 64 MiB。 |
| `FNX_ARENA_RESERVE_MIB` | `512，部分 Flash-Next 配置为 320 或 384` | 0–65536（MiB） | 为计算图、工作区和页表预留显存。sm_75 上最小卡容量为 20480–23552 MiB 时，Flash-Next 单路预留 320 MiB，多路预留 384 MiB。 |
| `FNX_IQ4_GU_GROUP` | `auto` | auto / 16 / 32 | 指定 Qwen4 IQ4_XS 门控和上投影的归约线程数。sm_75 双卡、上下文上限至少 512K、每次解码不超过 12 行时，自动模式对 NVLink 和 HostRing 单路使用 32，对启用对等通信的无草稿多路也使用 32。其他情况默认 16。改变归约宽度可能改变输出。 |
| `FNX_QSA_PAR_SELECT` | `auto` | auto / 0 / 1 | Qwen4 sm_75 双卡解码时，auto 在本步最长活跃序列达到 131072 个词元时启用 QSA 并行选择。其他配置默认关闭。0 强制关闭，1 全程启用。 |
| `FNX_QSA_COALESCED_SCORE` | `1` | 0 / 1 | 解码时对 QSA 评分使用合并访存。设为 0 恢复原访存方式。 |
| `FNX_QSA_PF_TILE` | `8` | 8 / 16 | 指定 QSA 预填充评分每块处理的行数。设为 16 恢复原分块。 |
| `FNX_FUSE_ATT_Q8` | `0` | 0 / 1 | 单跳通信且注意力头均分时，将注意力归并与 Q8_1 量化合并执行。 |
| `FNX_DF2_TILED_HEAD` | `1` | 0 / 1 | 分块存储并计算 Q8_0 草稿输出头。未显式指定 STRATA_DENSE_I8_TC_MIN_T 时，拆分引擎的稠密 INT8 阈值从 9 行降为 8 行。 |
| `FNX_DF2_TP2_HEAD` | `auto` | 0 / auto / 1 | 双卡按词表分片，HostRing 经主机交换。至少 32 行。自动模式在未分块且有 1024～2047 行时保留单卡，1 可强制分片。释放的显存可能改变 Flash-Next 自动选择的预填充分块及生成结果。 |
| `FNX_DF2_MAX_DRAFTS` | `7` | 0～7 | 限制草稿数量。0 按并发数和 --spec 计算。实际送验不超过有效词数。 |
| `FNX_DF2_BATCH_DRAFT` | `0` | 0 / 1 | 同卡最多合并四路草稿。开启分段计时或环形日志时逐路运行。动态调度下吞吐可能降低。 |
| `FNX_DF2_PINNED_ANCHOR` | `0` | 0 / 1 | 用锁页内存暂存每路锚点词向量。 |
| `FNX_DF2_ASYNC_DEFER` | `0` | 0 / 1 | 多路解码异步回传暂存的隐藏状态，由事件保证读取顺序。 |
| `FNX_DF2_FP16_KV` | `0` | 0 / 1 | 拆分引擎以半精度保存草稿环形键值缓存，不改变主模型缓存。 |
| `FNX_DF2_SM75_TC_ATTN` | `单槽且满足条件时为 1，其余 0` | 0 / 1 | SM75 使用张量核心计算 DFlash2 草稿注意力。隐藏宽度为 2048 或 2560、单槽且未启用双卡草稿时默认开启。 |
| `FNX_DF2_TRACE` | `0` | 0 / 1 | 跟踪草稿请求、实际合批槽数与耗时。 |
| `FNX_DF2_DUAL_GPU` | `0` | 0 / 1 / auto | 双卡草稿。auto 按第二张卡可用显存和预留量决定。 |
| `FNX_DF2_COST_V2` | `0` | 0 / 1 | 按固定开销和新增路数估算多路草稿成本。 |
| `FNX_DF2_PER_LANE_MS` | `0.5` | 毫秒 | 初始估计每增加一路的草稿成本。 |
| `FNX_DF2_LAYOUT_CUTOFF` | `0` | 0 / 1 | 按验证行布局提前截断低收益草稿。 |
| `FNX_DRAFT_MARGINAL` | `0` | 0 / 1 | 按单路草稿的预期增益决定长度。显式置信度或禁用自适应时无效。 |
| `FNX_MTP_AUTO_VOCAB` | `满足条件时为 1，其余 0` | 0 / 1 | Qwen4 外置 GGUF 默认开启。Flash-Next 仅 SM75 双卡 NVLink 单槽混合 Q4 默认开启（GGUF 类型 15，首层门控专家为 Q4_K、下投影为 Q5_1）。主模型词表为 248320 行时，MTP 自动查找有效的 64000 行中英双语词表，允许替换超过 65536 行的目录默认词表。显式 --draft-vocab 优先。 |
| `FNX_MTP_GRAPH_CHAIN` | `0` | 0 / 1 | 贪心多步草稿共用一次图启动。需词表和显存满足条件。 |
| `FNX_MTP_GRAPH_CHAIN_MAX_VOCAB` | `131072` | 至少 1024 | 大于此词数的草稿跳过链式图。 |
| `FNX_MTP_RESYNC` | `0` | 0 / 1 | 并发解码时重新同步失步的草稿状态。 |
| `FNX_CONC_ADAPT` | `sm_75 双卡 Flash-Next 动态池专家溢出时为 1，其余为 0` | 0 / 1 | 并发预填充时，专家未全部驻留则提高分块行数至预填充上限。显式开启时全驻留模型按输入长度分档。显式 FNX_CONC_PASS_ROWS 和 FNX_FORCE_PASS_ROWS 优先。分块变化可能改变输出。 Qwen4 开启 FNX_Q4_CONC_ADAPT 时会自动启用。 |
| `FNX_PRECAP` | `NVIDIA 为 0，AMD 为 1` | 0 / 1 | 预捕获常用多路验证图。 |
| `FNX_CAPTURE_AFTER` | `NVIDIA 为 0，AMD 为 2` | 非负整数 | 延迟捕获新布局，减少一次性图。 |
| `FNX_PRECAP_GRAPHS` | `64` | 正整数 | 多路预捕获图缓存上限。 |
| `FNX_BATCH_DRAFT_MAX_SLOTS` | `4` | 非负整数 | 允许并发草稿的最大槽数。0 禁用。 |
| `STRATA_IPC_BINARY_PROMPT` | `1` | 0 / 1 | 引擎支持时，以小端 32 位整数发送长提示。 |
| `STRATA_IPC_BINARY_PROMPT_MIN` | `8192` | 正整数 | 启用二进制传输的最短提示词数。 |
| `STRATA_COALESCE_PREFILL` | `0` | 非负整数 | 控制同时预读的请求数。可设为 4，0 关闭。 |
| `STRATA_COALESCE_WAIT_MS` | `0` | 非负整数 | 等待突发请求的毫秒数。可设为 15，0 关闭。 |
| `STRATA_ADMIT_SHORT_FIRST` | `0` | 非负整数 | 优先接纳不超过此词数的短请求。可设为 512，0 关闭。 |
| `FNX_CPU_COLD_MOE` | `0` | 0 / auto / 1 | 用 CPU 计算未驻留的受支持专家。显存借用后，解码期间推迟按时间回收空闲页。auto 在实际驻留率低于 85% 时启用。 |
| `FNX_CPU_COLD_MOE_MAX_T` | `8` | 0～16 | 允许 CPU 处理的最大窗口行数。0 禁用，超限走 GPU。16 路聚批需设为 16。 |
| `FNX_CPU_COLD_MOE_THREADS` | `8` | 1～64 | 每张卡的冷专家工作线程数。 |
| `FNX_CPU_COLD_BATCH` | `0` | 0 / 1 | 允许多路单步解码使用 CPU 冷专家，仍受最大窗口限制。 |
| `FNX_CPU_COLD_GROUP` | `1` | 0 / 1 | 在同一窗口内按专家合并行，共用权重。 |
| `FNX_CPU_COLD_AFFINITY` | `1` | 0 / 1 | 冷专家线程绑核仅对双卡 Windows 16 物理核处理器拓扑（每卡最多 8 线程）生效，其他拓扑自动静默跳过。 |
| `FNX_CPU_COLD_SPIN` | `0` | 0 / 1 | 冷专家线程休眠前自旋等待约 200 微秒。 |
| `FNX_CPU_COLD_AVX2` | `1` | 0 / 1 | 处理器支持时使用 AVX2 冷专家内核。 |
| `FNX_DRAFT_NO_EVICT` | `0` | 0 / 1 | 验证时仅草稿行需要的缺失专家不挤占缓存。 |
| `FNX_GPU_COLD_OVERLAP` | `Flash-Next CUDA SM75 双卡为 auto，其余为 0` | 0 / 1 / auto | 用第二条 CUDA 流搬运和计算缺失专家。0 关闭，1 开启，auto 仅在 Flash-Next 专家驻留不足 55%、4～8 行且未进行 MTP 验证时开启。 |
| `FNX_GDN_CONV_SLIDE` | `0` | 0 / 1 | Flash-Next 双卡。GDN 卷积使用滑动窗口。 |
| `FNX_PLE_CONV_SLIDE` | `0` | 0 / 1 | Flash-Next 双卡。PLE 卷积使用滑动窗口。 |
| `FNX_MOE_DOWN_TREE_REDUCE` | `1` | 0 / 1 | Flash-Next CUDA（非 HIP）单卡和双卡均适用。Q2_0、Q4_0、IQ4_NL 专家下投影统一采用树形归约，减少不同验证长度间的舍入差异。 |
| `FNX_LOWQ_UNIFORM_T` | `1` | 0 / 1 | Flash-Next CUDA（非 HIP）单卡和双卡均适用。统一 IQ3_XXS 单行解码和多行验证的计算分组。 |
| `FNX_GPU_SPLIT_DOWN` | `1` | 0 / 1 | Flash-Next CUDA（非 HIP）单卡和双卡均适用。双流模式下将专家下投影也分到两条流执行。 |
| `FNX_DRAFT_PROBATION` | `0` | 0 / 1 | Flash-Next CUDA（非 HIP）单卡和双卡均适用。仅草稿行命中的新专家以试用状态进入缓存，淘汰时优先回收。 |
| `FNX_HC_POLICY75` | `0` | 0 / 1 / 2 | Flash-Next 双卡。SM75 上选择 HC 分窗策略。0 沿用原策略，1 仅单行拆分，2 不拆分。 |
| `FNX_HOSTRING_TILE75` | `Flash-Next CUDA SM75 双卡 HostRing 为 1，其余为 0` | 0 / 1 | 单跳 HostRing 合并半精度消息，FP32 规约不启用。 |
| `FNX_ROUTE_SHARED75` | `0` | 0 / 1 | Flash-Next 双卡。SM75 上将显式缓存计划或统计合入低比特共享专家路由。 |
| `FNX_DF2_SM75_TC_GEMM` | `0` | 0 / 1 | SM75 使用 INT8 张量核心计算符合尺寸要求的 DFlash2 矩阵乘法。 |
| `FNX_DF2_SM75_Q4_TUNE` | `0` | 0 / 1 | 在具有 68 个 SM 的 SM75 上调整 DFlash2 的 Q4 矩阵乘法分段。 |
| `FNX_DF2_SMALL_TUNE` | `0` | 0 / 1 | DFlash2 的卷积、归一化与量化融合核使用 256 个线程。 |
| `FNX_DF2_AUTO_VOCAB` | `0` | 0 / 1 / off / full / 96k / 128k / bilingual / union | 自动选择可用的草稿词表。full 关闭自动选择，显式路径优先。 |
| `FNX_RESIDENCY_DRAFT_GATE` | `0` | 0 / 1 | 按实时专家驻留率限制并发投机路数。低于设定门限时使用低驻留上限，其余低于 85% 时最多四路。 |
| `FNX_DRAFT_MIN_RESIDENCY` | `0.55` | 0 … 1 | 并发投机限流和跳过 MTP 加载使用的驻留率下限。 |
| `FNX_LOW_RES_DRAFT_SLOTS` | `1` | 0 … 16 | 低于驻留率门限时的投机路数上限，不超过原有上限。 |
| `FNX_MTP_SKIP_LOW_RESIDENCY` | `满足条件时为 1，其余为 0` | 0 / 1 | 配置至少四槽且估算驻留率低于门限时跳过 MTP 加载，该进程即使仅剩一路也不再使用 MTP。仅 SM75 双卡 Flash-Next 混合 Q4（GGUF 类型 15，首层门控专家 Q4_K、下投影 Q5_1）、四槽、--spec 4、--lookup 0 且未指定草稿词表时默认开启。显式设置 FNX_BATCH_DRAFT_MAX_SLOTS 或显式关闭 FNX_RESIDENCY_DRAFT_GATE 时不跳过。 |
| `FNX_ROWCOST_COLD_INIT` | `0` | 0 / 1 | 按未驻留专家比例和槽大小估算并发验证成本，启用冷启动拟合和探索退避。 |
| `FNX_DF2_EMA_PURE` | `0` | 0 / 1 | 仅用 DFlash2 草稿核心耗时更新成本估计，排除延迟补算等开销。 |
| `FNX_ROLLING_SUFFIX` | `0` | 0 / 1 / auto | 滚动后缀匹配。auto 按最短上下文阈值启用，需开启查找。 |
| `FNX_SUFFIX_MIN_MATCH` | `4` | 3 … 64 | 滚动后缀至少匹配的词元数。 |
| `FNX_SUFFIX_COLD_CAP` | `0` | 0 / 1 | 后缀匹配按驻留率限制草稿。低于 85% 时最多送验六词，低于 55% 时至少匹配六词且最多送验四词。 |
| `FNX_WINDOW_SUBMIT75` | `0` | 0 / 1 | 每 200 个图执行窗口报告提交、显卡计算、卡间耗时差、唤醒间隔和窗口间隔的均值。 |
| `FNX_PF_MOE_HMMA75` | `1` | 0 / 1 | 仅限 Flash-Next 的 CUDA SM75 引擎。预填充专家矩阵乘法使用 HMMA.1688 和 ldmatrix。 |
| `FNX_PF_MOE_TILE75` | `1` | 0 / 1 | 仅限 Flash-Next 的 CUDA SM75 引擎。预填充专家短任务使用紧凑分块。 |
| `FNX_PF_MOE_UNPACK75` | `Q4_K 为 1，其余为 0` | 0 / 1 | 仅限 Flash-Next 的 CUDA SM75 引擎。预填充专家使用低寄存器占用的 Q2_0、IQ3_XXS 和 Q4_K 解包。显式设置同时覆盖这三种类型。 |
| `FNX_PF_ATTN_SMEM75` | `1` | 0 / 1 | 仅限 Flash-Next 的 CUDA SM75 引擎。预填充注意力复用共享内存，每块从 43456 字节减至 26816 字节。 |
| `FNX_PF_ROUTE_SCAN` | `0` | 0 / 1 | 仅限 Flash-Next 的 CUDA SM75 引擎。按专家计数和前缀和生成路由任务。 |
| `FNX_PF_HC_UP_MIX` | `0` | 0 / 1 | 仅限 Flash-Next 的 CUDA SM75 引擎。融合超连接的上投影与混合计算。 |
| `FNX_PF_HC_EPILOGUE` | `0` | 0 / 1 | 仅限 Flash-Next 的 CUDA SM75 引擎。融合下投影与激活，裁剪末层计算并保留草稿所需的残差。可能改变输出。 |
| `FNX_PF_RING_DIRECT_NK1` | `双卡 HostRing 为 1，其余为 0` | 0 / 1 | 仅限 Flash-Next 的 CUDA SM75 引擎。只有一个分块时在原计算流上执行环形规约。 |
| `FNX_PF_NVLINK_SM_RING` | `-1` | -1 / 0 / 1 | 仅限 Flash-Next 的 CUDA SM75 引擎。双卡 NVLink 通过计算单元直接写入对端显存。-1 仅在单分块时启用，0 关闭，1 也用于多分块。开启 DMA 校验时不走直写。 |
| `FNX_PF_HC_PIPE75` | `0` | 0 / 1 | 仅限 Flash-Next 的 CUDA SM75 引擎。双卡 NVLink 在单分块且至少 2048 行时尝试分段执行超连接投影。可能改变输出。 |
| `FNX_PF_Q8_VEC` | `双卡为 1，其余为 0` | 0 / 1 | 仅限 Flash-Next 的 CUDA SM75 引擎。向量化读取并反量化 Q8 权重。 |
| `FNX_PF_Q8_IMMA75` | `0` | 0 / 1 | 仅限 Flash-Next 的 CUDA SM75 引擎。实验性分块 INT8 矩阵乘法，量化激活值可能改变输出。 |
| `FNX_PF_F16ACC_SCOPE` | `-1` | -1 / 0–7 | 仅限 Flash-Next 的 CUDA SM75 引擎。-1 沿用 FNX_PF_F16ACC，0 禁用半精度累加。位掩码 1 为稠密层、2 为共享专家、4 为超连接，可相加。累加结果超出半精度范围时可能溢出。 |
| `FNX_DENSE_IMMA_LOWQ` | `0` | 0 / 1 | 仅限 Flash-Next 的 CUDA SM75 引擎。直接读取 Q3_K 和 IQ4_XS 稠密权重，跳过 Q8 重量化，可能改变输出。 |
| `FNX_DENSE_Q8_COMPACT` | `0` | 0 / 1 | 仅限 Flash-Next 的 CUDA SM75 引擎。以无损码表压缩稠密 Q8，优先于 FNX_DENSE_IMMA_LOWQ。 |
| `FNX_DENSE_RESIDENCY_AUTO` | `0` | 0 / 1 | 仅限 Flash-Next 的 CUDA SM75 引擎。单次装载时先分配预填充缓冲，再按稠密压缩节省量下调默认 3 GiB 专家内存预算，每卡留 32 MiB 余量。显式预算和自动估算优先。 |
| `FNX_Q8_KV_GUARD` | `1` | 0 / 1 | 为 Q8 预填充预留 KV 扩容空间。 |
| `FNX_PF_DYN_PASS` | `1` | 0 / 1 | 根据显存预算动态选择预填充分块。 |
| `FNX_Q4_CONC_ADAPT` | `1` | 0 / 1 | 按时间预算调整 Qwen4 并发接入时的预填充与解码间隔。FNX_CONC_DECODE_STEPS 在此预算开启时默认为 1，否则为 2。 |
| `FNX_Q4_ATTN_SMEM_REUSE` | `1` | 0 / 1 | Qwen4 提示注意力复用共享内存。 |
| `FNX_PF_HR_SPLIT_NK1` | `1` | 0 / 1 | 双卡 HostRing 对符合条件的单块提示拆分流水，重叠传输与计算。 |
| `FNX_PF_HR_SMALL_1HOP` | `1` | 0 / 1 | 双卡 HostRing 小块走单跳传输。 |
| `FNX_CKPT_ASYNC` | `0` | 0 / 1 | 异步传输检查点。未指定 FNX_PINNED_CACHE_MIB 时，开启后默认 512 MiB，关闭时为 0。 |
| `FNX_COLD_STAGE_SPLIT` | `0` | 0 / 1 | 拆分冷专家暂存区。 |
| `FNX_CONC_PASS_MS` | `500` | 正整数 | Qwen4 自适应接入的预填充时间预算（毫秒）。 |
| `FNX_CPU_COLD_HYBRID_MAX` | `0` | 0/1/2 | 混合执行时交给 CPU 的冷专家上限。 |
| `FNX_DENSE_COMPACT_DOUBLE_ROWS` | `继承FNX_DENSE_Q8_COMPACT_V2（默认 0）` | 0 / 1 | 紧凑矩阵每次处理双行。 |
| `FNX_DENSE_COMPACT_FUSE` | `继承FNX_DENSE_Q8_COMPACT_V2（默认 0）` | 0 / 1 | 融合紧凑矩阵计算。 |
| `FNX_DENSE_COMPACT_POLICY` | `继承FNX_DENSE_Q8_COMPACT_V2（默认 0）` | 0 / 1 | 依据形状选择紧凑矩阵内核。 |
| `FNX_DENSE_COMPACT_PREFILL` | `继承FNX_DENSE_Q8_COMPACT_V2（默认 0）` | 0 / 1 | 在预填充中使用紧凑权重。 |
| `FNX_DENSE_COMPACT_QK` | `0` | 0 / 1 | 启用精确紧凑权重转换。 |
| `FNX_DENSE_COMPACT_SPLIT` | `继承FNX_DENSE_Q8_COMPACT_V2（默认 0）` | 0 / 1 | 拆分紧凑矩阵计算。 |
| `FNX_DENSE_PACK_SIMD` | `1` | 0 / 1 | 仅在使用紧凑打包且支持 AVX2/F16C 时加速 Q4_K、Q5_K、Q6_K 转换。 |
| `FNX_DENSE_PACK_THREADS` | `1` | 1–32 | 紧凑打包线程上限，开启 FNX_DENSE_Q8_COMPACT_V2 或 FNX_DENSE_COMPACT_QK 时默认 8。 |
| `FNX_DENSE_Q8_COMPACT_V2` | `0` | 0 / 1 | 启用第二版紧凑权重路径及配套内核。 |
| `FNX_DF2_ADMIT_WARM` | `0` | 0 / 1 | 接入时预热 DFlash2。 |
| `FNX_DF2_ALIGN4_PENALTY_MS` | `4.0` | 非负数 | DFlash2 长上下文对齐决策的代价（毫秒）。 |
| `FNX_DF2_ASYNC_CTX` | `0` | 0 / 1 | 异步处理 DFlash2 上下文。 |
| `FNX_DF2_COLD_ADAPT` | `0` | 0 / 1 | 冷专家溢出时允许自适应调节草稿。 |
| `FNX_DF2_COMPACT_CTX` | `0` | 0 / 1 | 批量草稿使用紧凑上下文。 |
| `FNX_DF2_CONV_TREE_RED` | `0` | 0 / 1 | DFlash2 卷积使用树形归约。 |
| `FNX_DF2_DUAL_RESERVE_MIB` | `4096` | 非负整数 | 双卡草稿自动决策为第二张卡保留的显存（MiB）。 |
| `FNX_DF2_GREEDY_TOP1` | `0` | 0 / 1 | 贪心草稿只选最高分候选。 |
| `FNX_DF2_LONG_CTX_ALIGN4` | `0` | 0 / 1 | 长上下文优先按四行对齐草稿验证。 |
| `FNX_DF2_LONG_CTX_POS` | `32768` | ≥1024 | 启用长上下文对齐的位置阈值。 |
| `FNX_DF2_MASK_GRAPH_CACHE` | `0` | 0 / 1 | 按活动掩码缓存批量草稿图。 |
| `FNX_DF2_MULTI_GRAPH_CACHE` | `0` | 0 / 1 | 多路草稿启用验证图缓存配置。 |
| `FNX_DF2_PRECAP_GRAPHS` | `128` | 正整数 | 多路草稿图缓存启用时的预捕获上限。 |
| `FNX_DF2_Q4_HEAD` | `0` | 0 / 1 | 将 Q8 草稿输出头转换为 Q4。 |
| `FNX_DF2_SM75_BATCH_TC` | `0` | 0 / 1 | SM75 批量草稿使用张量核心。 |
| `FNX_DF2_TP2_HEAD_BIAS` | `未设置（对半）` | 0 / off / symmetric / auto / 0.5–1 | 指定第二张卡承担的输出头比例，auto 按可用显存调整。 |
| `FNX_DRAFT_MID_RESIDENCY` | `0.82` | 0–1 | 草稿中等驻留率阈值，下限为最小驻留率。 |
| `FNX_EC_2HIT` | `0` | 0 / 1 | 专家缓存使用二次命中策略。 |
| `FNX_GRAPH_IO_PACK` | `0` | 0 / 1 | 合并图输入输出传输。 |
| `FNX_MID_RES_CUTOFF_SLOTS` | `6` | 1–MAX_SLOTS | 中等驻留率下限制草稿的槽数阈值。 |
| `FNX_MOE_FUSE_SWIGLU_FP16` | `0` | 0 / 1 | 融合专家半精度 SwiGLU。 |
| `FNX_PF_CPU_COLD_FP16` | `0` | 0 / 1 | 预填充时 CPU 冷专家启用半精度路径。 |
| `FNX_PF_HCS_FORCE` | `-1` | -1/0/1/2 | 强制预填充 HCS 分割模式，-1 沿用 FNX_PF_HCSPLIT。 |
| `FNX_PF_HC_TRIM_IO` | `0` | 0 / 1 | 缩减预填充 HC 读写，开启检查时无效。 |
| `FNX_PF_LOOKAHEAD_FILTER` | `0` | 0 / 1 | 按前瞻信息过滤预填充候选。 |
| `FNX_PF_LOOKAHEAD_PCT` | `70` | 0–100 | 前瞻过滤百分比。 |
| `FNX_PF_PASS_TRACE` | `0` | 0 / 1 | 输出预填充分块决策日志。 |
| `FNX_PF_Q2_MAX_PASS` | `2` | 1/2/4 | Q2 自动驻留策略的最大分块数。 |
| `FNX_PF_REFILL_WEIGHT` | `1.0` | 0–1000 | 暂存区回填代价权重。 |
| `FNX_PF_ROUTE_HIST` | `0` | 0 / 1 | 使用直方图统计专家路由。 |
| `FNX_PF_STAGE_REFILL` | `0` | 0 / 1 | 预填充时回填暂存区。 |
| `FNX_PF_XPASS_PREFETCH` | `0` | 0 / 1 | 跨预填充块预取。 |
| `FNX_Q4_MOE_COMPACT` | `0` | 0 / 1 | Qwen4 使用紧凑专家计算。 |
| `FNX_Q4_MOE_HMMA1688` | `0` | 0 / 1 | Qwen4 专家门控与下投影启用 HMMA1688。 |
| `FNX_Q4_MOE_HMMA1688_DOWN` | `继承FNX_Q4_MOE_HMMA1688（默认 0）` | 0 / 1 | 下投影单独选择 HMMA1688。 |
| `FNX_Q4_MOE_HMMA1688_GATE` | `继承FNX_Q4_MOE_HMMA1688（默认 0）` | 0 / 1 | 门控单独选择 HMMA1688。 |
| `FNX_Q4_Q8_VEC` | `0` | 0 / 1 | Qwen4 预填充使用 Q8 向量化内核。 |
| `FNX_Q8_KV_GUARD_POS` | `4096` | 0–262144 | KV 保护预留的位置数。 |
| `FNX_QSA_GRID_TRIM` | `0` | 0 / 1 | 缩小 QSA 计算网格。 |
| `FNX_QSA_PF_PAR_SELECT` | `0` | 0 / 1 | 预填充时并行选择 QSA 候选。 |
| `FNX_RESIDENCY_AUTO_FULL` | `0` | 0 / 1 | Flash-Next Q2 自动尝试专家全驻留。 |
| `FNX_ROLLING_SUFFIX_MIN_CTX` | `8192` | 非负整数 | 滚动后缀匹配最短上下文，显式开启模式默认 0，自动模式默认 8192。 |
| `FNX_SNAP_TRIM` | `0` | 0 / 1 | 指针轮转回滚时缩减验证快照。 |
| `FNX_SUFFIX_CURSOR_HINT` | `0` | 0 / 1 | 后缀匹配复用游标提示。 |
| `FNX_VERIFY_ROWS_CAPTURE_AFTER` | `继承FNX_CAPTURE_AFTER` | 非负整数 | 捕获验证行布局图之前的等待次数。 |
| `FNX_VERIFY_ROWS_LRU` | `0` | 非负整数 | 验证图最近最少使用缓存容量，0 关闭专用缓存。 |
| `FNX_WAIT_EVENT_SYNC` | `0` | 0 / 1 | 预填充等待采用事件同步。 |
| `STRATA_COALESCE_DIAG` | `0` | 0 / 1 | 输出合并预读和接入调度诊断。 |

