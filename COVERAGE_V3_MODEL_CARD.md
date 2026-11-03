# Coverage SFT model card

通过预注册晋升条件，默认采用选定设置的 seed42。

Default model: `standard_42`. Base: `mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit` revision `b3252a2f97102b1fb1571fec2c9b27219a8536be`.

Last4 transformer layers, LoRA rank8/scale16/dropout0;1,318,912 trainable parameters. Exact retained-C42 initialization is independently verified. Full selected-seed quality, fixed criteria and limitations appear in README and results.json.

942 expanded source groups +107 anchor inputs; supervised targets are canonical source-reference modules that passed finite pytest qualification, not certified human gold. KodCode CC BY-NC4.0 and MBPP CC BY4.0 attribution and limits accompany this educational noncommercial release.

All selected seeds are included; the losing pilot is included as an experimental artifact. No training/evaluation seed is chosen after final scores. Default promotion follows only the frozen criteria. Base weights and raw datasets are excluded.
