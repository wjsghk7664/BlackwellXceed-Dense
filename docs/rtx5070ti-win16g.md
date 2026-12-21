# Reproduce the RTX 5070 Ti Win16G run

[BlackwellXceed-Dense d5343e1](https://github.com/wjsghk7664/BlackwellXceed-Dense/tree/d5343e18ca357b2edd5b002df1de4673dafac062) (v0.1.1), Release, `120a-real`, CUDA 13.2.78, driver 595.112.07, Ubuntu 26.04.1 x86-64, Ryzen 7 5700X and one RTX 5070 Ti 16 GB with a 300 W power limit. Other inference servers were stopped.

Use Bash and jq with the [Win16G bundle](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ/tree/d3bcfe7d3cdf0ad15ad8880a35554b1b66c973a4) and the [Xceed C1 prompts](https://github.com/wjsghk7664/AmpereXceed/tree/e02c8b276b83fb1bea0760f099576b19f8ec321a/benchmarks/prompts/qwen4_35b). The BXD CLI reads the prompt and optional schema from the top level of each file. Extract the single item without changing either field.

```bash
# Set BXD to the binary, MODELS to the Win16G directory and C1 to the qwen4_35b directory.
target="$MODELS/muse_glimmer_1_5_30b_blackwell_win16g.gguf"
draft="$MODELS/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf"

"$BXD" run --model "$target" --drafter none --kv-q8 \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 --reps 3

cases=()
relaxed=()
for lang in sparkdash sparkdash_ko; do
  mkdir -p "cases/$lang"
  for kind in structured code json json_guided prose; do
    path="$lang/${kind}_c1.json"
    jq '.items[0]' "$C1/$path" > "cases/$path"
    cases+=(--prompt-file "cases/$path")
    case "$kind" in
      code|json|prose) relaxed+=(--prompt-file "cases/$path") ;;
    esac
  done
done
base=(run --model "$target" --ctx 4096 --kv-q8 --chat --reasoning-effort auto
      --temp 0 --max-tokens 256 --reps 3)
"$BXD" "${base[@]}" --drafter none     --spec-m 1  --no-relax "${cases[@]}"
"$BXD" "${base[@]}" --drafter "$draft" --spec-m 16 --no-relax "${cases[@]}"
"$BXD" "${base[@]}" --drafter "$draft" --spec-m 8  --no-relax "${cases[@]}"
"$BXD" "${base[@]}" --drafter "$draft" --spec-m 16 --relax 0.30 --relax-prose 0.10 "${relaxed[@]}"

# gray.png is a 512×512 RGB PNG with all channels set to 128.
"$BXD" vision-check --mmproj "$MODELS/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf" \
  --image gray.png --reps 3
```

BXD warms up before timing. Each decode cell uses the fastest of three runs and the corresponding mean tokens per round (`E[tau]`). The decode rate excludes prefill. The relaxed runs can change the generated tokens. Guided JSON uses the supplied schema. The vision figure is encoder time alone.

## Output checks

Both code prompts ended at 88 tokens in the AR and strict runs. The other eight prompts reached the 256-token cap. Guided JSON was a valid prefix at the cap. BXD excludes the first token from the decode rate, leaving 87 or 255 timed tokens in those runs.

Strict means `--no-relax`. Comparing the CLI's printed output for the selected runs with AR, 9 of 10 matched at M=16 (Korean prose differed) and 6 of 10 at M=8 (prose and guided JSON differed in both languages). These measurements describe throughput. They do not establish token parity or answer quality.
