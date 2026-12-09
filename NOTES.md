# SoulX-Singer SVS runtime 鈥?瀹炵幇绗旇

## 鐜涓庣増鏈?

| 椤?| 鍊?|
|---|---|
| ggml | **v0.19.0** @ `30bf8685ed4eb0a47f2b06229543327749904150` |
| GPU | RTX 2070 8GB |
| Vulkan | SDK 1.4.363, instance 1.4.362 |
| 宸ュ叿閾?| MSVC 14.50.35717 (BuildTools), CMake 4.4.3, Ninja锛圴S 鑷甫锛?|
| 鏉冮噸 | `J:\SoulX-Singer-main\pretrained_models\SoulX-Singer\model.pt` (2.82 GB, FP32) |

Vulkan 鑳藉姏锛歚fp16: 1 | bf16: 1 | int dot: 1 | matrix cores: NV_coopmat2v`
锛堟棭鏈熷垽鏂慨姝ｏ細Turing 涓婄殑 Vulkan 纭湁 coopmat2 璺緞銆傦級

鍚庣鍚嶆槸 **`Vulkan0`**锛堜笉鏄?`vulkan`锛夈€?

---

## 瀵规媿缁撴灉锛圴ulkan锛屼笌 Python 鍙傝€冨姣旓級

| 闃舵 | cosine | max_abs |
|---|---|---|
| reference_mel | **1.00000000** | 1.55e-4 |
| conditioning (preflow+f0) | **0.99999960** | 1.33e-2 |
| vel_cond (`--steps 2`) | **0.99999586** | 2.4e-2 |
| vel_uncond (`--steps 2`) | **0.99999279** | 4.4e-2 |
| vocos_spec | **0.99997193** | 4.5e0 |
| waveform (iSTFT) | **0.99992666** | 1.53e-1 |

`--stage velocity` 鐨?`t` 鐢?`--steps` 鍐冲畾锛坄t = 0.5/steps`锛夈€傚弬鑰冩枃浠?
`vel_*_0.npy` 鏄寜 `--vel-steps 2` 鐢熸垚鐨勶紝鎵€浠ュ鎷嶆椂蹇呴』浼?`--steps 2`锛?
鍚﹀垯 cosine 鍙湁 0.83锛堣繖鏄?t 涓嶅尮閰嶏紝涓嶆槸鍥炲綊锛夈€?

---

## 鎬ц兘

| 闃舵 | 鏃堕棿 |
|---|---|
| 妯″瀷鍔犺浇 (2.8 GB) | 3.7鈥?.8 s |
| DiT 32 姝?denoise | 24鈥?5 s锛堣繍琛岄棿鏈夋尝鍔級 |
| Vocos 澹扮爜 | 2.3 s |
| DiT arena (flash attn) | 296 MiB |
| DiT arena (鏄惧紡 attn) | 2126 MiB |

---

## 鍏抽敭鍧戯紙鎸夎俯鍒扮殑椤哄簭锛?

### 1. `std::ftell` 鍦?>2 GB 鏂囦欢涓婅繑鍥?-1
MSVC 鐨?`long` 鏄?32 浣嶃€傚繀椤荤敤 `_fseeki64` / `_ftelli64`銆?

### 2. `ggml_init({64<<20, nullptr, true})` 澶ф嫭鍙峰垵濮嬪寲浼氱粦閿欏瓧娈?
`true` 琚粦鍒?`mem_buffer` 鑰屼笉鏄?`no_alloc`锛屽鑷?`ggml_can_mul_mat` 鏂█銆?
蹇呴』鏄惧紡鐢?`ggml_init_params`銆?

### 3. `ggml_conv_1d` 涓嶆敮鎸?depthwise
`GGML_ASSERT(b->ne[1] == a->ne[1])`銆傝鐢?`ggml_conv_1d_dw`銆?

### 4. `ggml_conv_1d` 杈撳嚭鏄?`{OL, OC, N}`
bias 瑕?reshape 鎴?`{1, C}`锛屼笉鏄?`{C, 1}`銆?

### 5. `ggml_sum_rows` / `ggml_mean` 褰掔害 ne0
GRN 瑕佹部 note 杞达紝蹇呴』鍏?transpose銆?

### 6. `ggml_gelu` 鏄?tanh 杩戜技
鍙傝€冪敤绮剧‘ erf锛岃鐢?`ggml_gelu_erf`銆?

### 7. `ggml_soft_max_ext` 鐨?mask 绾︽潫
`mask->ne[0] == a->ne[0]` 涓?`mask->ne[1] >= a->ne[1]`銆?

### 8. 鏄惧紡 attention 鐨勮酱搴?
```
kp = permute(k,0,2,1,3); qp = permute(q,0,2,1,3)
kq = mul_mat(kp,qp); softmax
vt = permute(v,1,2,0,3); kqv = mul_mat(vt,kq)
out = permute(kqv,0,2,1,3)
```

### 9. preflow 蹇呴』 prompt / target 鍒嗘璺?
娣卞害鍗风Н娌?note 杞达紝鎷兼帴鍚庤窇浼氳鍗风Н鐪嬪埌璺ㄧ晫涓婁笅鏂囥€?

### 10. uncond 鍒嗘敮鐨?cond 涓嶆槸 0
鍙傝€冨杺 `zeros_like(cond)`锛屼絾妯″瀷鍐呴儴浠嶈窇 `cond_mlp`锛屾墍浠ヨ礋鍒嗘敮鐢ㄧ殑鏄?
`cond_mlp(0)` 鈥斺€?涓€涓潪闆跺父閲忥紙bias 缁?SiLU 瀛樻椿锛夈€傚繀椤诲崟鐙畻
锛坄compute_uncond_vec`锛夈€?

### 11. npy 鐨?Fortran / C order 蹇呴』鍒嗗埆澶勭悊
`np.save` 瀵硅浆缃暟缁勫啓 `fortran_order: True`銆傚姞杞藉櫒蹇呴』璇?header 鍒ゆ柇锛?
涓嶈兘鏃犳潯浠惰浆缃紙鏈」鐩?`mel.npy` 鎭板ソ鏄?C-order锛夈€?

### 12. Vocos 鐨?LayerNorm 蹇呴』鍦?`{1024, T}` 涓婂仛
`ggml_conv_1d` 杈撳嚭鏄?`{T, OC}`锛岃鍏?transpose 鎴?`{OC, T}` 鍐?`ggml_norm`銆?

### 13. `np.rint` / `np.round` 鏄摱琛屽鑸嶅叆
`mel2note` 蹇呴』鏄惧紡 round-half-to-even锛屽惁鍒?9 + 27 涓綅缃亸绉?1 甯с€?

### 14. Python 鍐呯疆 `sum()` 鐢ㄨˉ鍋挎眰鍜?
鏈寸礌绱姞浼氬樊涓€甯э紙2547 vs 2548锛夈€傚弬鑰冧晶瑕佺敤 Neumaier 琛ュ伩銆?

### 15. `ggml_flash_attn_ext` 瑕佹眰 mask 鏄?F16
`GGML_ASSERT(mask->type == GGML_TYPE_F16)`銆?

### 16. `ggml_flash_attn_ext` 鐨勮緭鍑哄凡缁忔槸 `{hd, heads, N, 1}`
`result->ne = {v->ne[0], q->ne[2], q->ne[1], q->ne[3]}`銆?*涓嶈鍐?permute**锛?
澶氫竴娆?permute 浼氳 cosine 鎺夊埌 0.015銆?

### 17. `ggml_cpy` 鐨勭粨鏋滄槸鐩爣寮犻噺鐨勮鍥?
`ggml_view_tensor(ctx, b)` 鈥斺€?璺ㄥ浘浜ゆ帴涓嶅彲闈犮€備笉瑕佺敤瀹冨仛鍥鹃棿鏁版嵁浼犻€掋€?

### 18. 鍏变韩涓€涓?gallocr 缁欏寮犲浘涓嶅畨鍏?
姣忔 `alloc_graph` 浼氶噸鏄犲皠 buffer锛岃鍏堝墠鍒嗛厤鐨勫浘鐨勫紶閲忓湴鍧€澶辨晥銆傛瘡寮犲浘
鍚勮嚜涓€涓?gallocr銆傦紙flash attention 璁╁崟鍥?arena 鍙湁 ~300 MiB锛屽鐢ㄣ€傦級

### 19. **`ggml_scale(鏈垵濮嬪寲寮犻噺, 0.0f)` 涓嶆槸闆?*
`0 * NaN/Inf = NaN/Inf`銆傜敤 `ggml_new_tensor` 寤虹殑寮犻噺鏄湭鍒濆鍖栫殑 arena
鍐呭瓨锛屼箻 0 浼氫繚鐣欏瀮鍦俱€傚繀椤讳粠**宸插垵濮嬪寲鐨勫紶閲?*娲剧敓闆讹細

```cpp
// 閿欒
auto z = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, 1), 0.0f);
// 姝ｇ‘
auto z = ggml_scale(ctx, ggml_reshape_2d(ctx, bias_tensor, kHidden, 1), 0.0f);
```

鏈」鐩俯浜嗕袱澶勶細璐熷悜 lane 鐨?zeros 鍓嶇紑銆乣cond_mlp(0)` 鐨勮緭鍏ャ€?

### 20. **arena 甯冨眬浼氬奖鍝嶆暟鍊肩粨鏋?*
缁欏浘**鏈夋潯浠跺湴**澧炲姞杈撳嚭寮犻噺銆佹垨鍦?`ctx_io` 閲?*鏈夋潯浠跺湴**澶氬垎閰嶄竴涓?tensor锛?
閮戒細鏀瑰彉 arena 甯冨眬锛岃繘鑰岃缁撴灉浜х敓鍙宸紓锛堟湰椤圭洰鏇惧洜姝よ銆? 鍛戒腑鐨勭紦瀛?
璺緞銆嶄笌鍩虹嚎鍋忕鍒?cosine 0.87锛夈€?

瑙勯伩鏂规硶锛氳涓嶅悓妯″紡鏋勫缓鍑?*瀹屽叏鐩稿悓**鐨勫浘鍜?`ctx_io`锛堣鍔犵殑
`ggml_set_output` / persistent tensor 灏辨棤鏉′欢鍔犱笂锛夛紝鍐嶅湪 host 渚у喅瀹氭槸鍚?
浣跨敤銆備唬浠锋槸榛樿璺緞澶氫竴涓?`{1024, 2T}` 杈撳嚭锛堢害 23 MB锛夈€?

---

## 绮惧害涓庨噺鍖栵紙M2锛?

### 瀹炴祴锛圧TX 2070锛?2 姝ワ紝T=2869 / L=2548锛?

denoise 涓哄悓鎵规浜ら敊娴嬮噺 3 娆＄殑涓綅鏁帮紙鍗曟璺ㄦ壒娆℃祴閲忔柟宸彲杈?卤20%锛?
鍙湁浜ら敊娴嬮噺鍙瘮锛夈€?

| 鏍煎紡 | 鏂囦欢 | 鍔犺浇 | denoise(32) | 宄板€兼樉瀛?| vel_cond | vel_uncond | vocos_spec | waveform |
|---|---|---|---|---|---|---|---|---|
| `f32` | 2818 MB | 3817 ms | 32.8 s | 5337 MiB | 0.99999572 | 0.99999279 | 0.99997193 | 0.99992666 |
| **`f16`** | **1410 MB** | **2495 ms** | **29.5 s** | **3953 MiB** | 0.99999583 | 0.99999276 | 0.99997370 | 0.99992521 |
| `q8` | 801 MB | 1638 ms | 28.6 s | 3425 MiB | 0.99998958 | 0.99998158 | 0.99986810 | 0.99945252 |

**F16 鏄粯璁?*锛氫綋绉?鏄惧瓨鍑忓崐銆佸姞杞藉揩 35%銆乨enoise 蹇?10%锛岃€屽鎷嶆寚鏍囦笌 F32
瀹屽叏涓€鑷达紙宸紓閮藉湪鍣０鍐咃級銆傝繖鏉＄粨璁哄緢骞插噣鈥斺€擣16 鏄函鏀剁泭銆?

**Q8_0 鏄彲閫?*锛氭樉瀛樺啀鐪?528 MiB銆佸姞杞藉啀蹇?34%銆侀€熷害鍐嶅揩 3%锛屼絾 waveform
cosine 浠?0.99993 鎺夊埌 0.99945銆傝繖鏄?*鍙祴**鐨勪笅闄嶏紙涓嶆槸鍣０锛夛紝閫傚悎灏忔樉瀛橈紝
榛樿涓嶅惎鐢ㄣ€?

### Q8_0 瀹炵幇瑕佺偣

- 鍧楀竷灞€ `block_q8_0 = { fp16 d; int8 qs[32] }` = 34 瀛楄妭 / 32 鍊硷紝
  鍧楁部 **ne0**锛坱orch 鏈€鍚庝竴缁达級鎺掑垪銆?
- 蹇呴』澶嶅埢 `quantize_row_q8_0_ref` 鐨勮垗鍏ヨ涔夛細
  ```
  d  = amax / 127;  id = 1/d (d==0 鏃跺彇 0)
  qs = roundf(x * id)        # roundf = 鍗婂€艰繙绂婚浂锛屼笉鏄?np.rint 鐨勫崐鍊煎彇鍋?
  ```
  鐢?`np.rint` 浼氬湪鎭板ソ .5 鐨勫厓绱犱笂涓?ggml 涓嶄竴鑷淬€傚疄鐜伴噷鐢?
  `trunc(x + copysign(0.5, x))`銆?
- 娉ㄦ剰 `id` 鐢?**float 鐨?d** 绠楀嚭锛岃€屽瓨鐩樼殑鏄?`fp16(d)` 鈥斺€?涓よ€呬笉鍚岋紝
  涓嶈鐢?fp16 鐨?d 鍘诲弽绠?id銆?
- 鍙噺鍖?matmul 鏉冮噸锛堢櫧鍚嶅崟瑙?`export_svs.py: Q8_PATTERNS`锛夛細
  DiT 鐨?q/k/v/o + gate/up/down銆佸悇 mlp銆乣cond_emb`銆乂ocos 鐨?
  `pwconv1/pwconv2`/`head.out`銆俷orm / bias / 鍗风Н鏍革紙ne0=7锛屾棤娉曟寜 32 鍒嗗潡锛?
  璧?`get_rows` 鐨?embedding 琛?/ istft window 涓€寰嬩繚鎸?F16 鎴?F32銆?

### 椤哄甫淇帀鐨?bug

`build_modulation_bank` 鍘熸潵鎸?`kHidden * sizeof(float)` 浠庨€愬眰 norm 鏉冮噸璇?
1024 涓?float銆傛潈閲嶅彉 F16 鍚庡紶閲忓彧鏈変竴鍗婂瓧鑺傦紝鐩存帴瑙﹀彂
`tensor read out of bounds` 鏂█銆傛敼鎴愭寜瀹為檯绫诲瀷璇诲彇骞惰浆鎹紙`read_as_f32`锛夛紝
鍚屾椂璁?modulation bank 璺熼殢婧愭潈閲嶇被鍨嬶紙F16 妯″瀷涓?184 MB 鈫?92 MB锛夈€?

鍙﹀鍦?`load_model` 閲屽姞浜嗕竴鏉?`e.nbytes != ggml_nbytes(t)` 鐨勬樉寮忔牎楠屸€斺€?
閲忓寲鏍煎紡鏈€瀹规槗閿欑殑灏辨槸琛屽锛坄ggml_row_size`锛夛紝鎻愬墠鎶ラ敊姣斿湪
`ggml_backend_tensor_set` 閲屾挒鏂█濂藉畾浣嶃€?

### 杩樻病鍋氱殑

- **F16 婵€娲昏绠?*锛氱洰鍓嶆縺娲讳粛鏄?F32锛堝彧鏈夋潈閲嶆槸浣庣簿搴︼級銆俈ulkan 鏈?F16
  matmul 鐫€鑹插櫒锛屾妸涓棿婵€娲讳篃闄嶅埌 F16 鍙互鍐嶇渷涓€鍗婂甫瀹斤紝浣嗘暟鍊奸闄╂洿楂橈紝
  闇€瑕佸崟鐙竴杞獙璇併€?
- 娣峰悎绮惧害绛栫暐鐩墠鏄€屾寜寮犻噺鍚嶇櫧鍚嶅崟銆嶏紝涓嶆槸鎸夋晱鎰熷害鍒嗘瀽銆傝嫢瑕佸啀鍘嬶紝搴旇
  閫愬眰閲忓寲璇樊褰掑洜锛岀湅鍝嚑灞傚彲浠ヨ繘涓€姝ラ檷鍒?Q6/Q4銆?

---

## 鍩虹嚎鐢ㄤ緥锛堥」鐩瀹氾級

**鍩哄噯鐢ㄤ緥瑕佹眰 `prompt_frames == target_frames`銆?* 鐢?
`tools/make_equal_length_case.py` 浠庣幇鏈夋暟鎹瀯閫狅細鎶?target 鍏冩暟鎹埅鏂埌涓?
prompt 鐩稿悓鐨勫抚鏁帮紙淇濇寔 prompt / target 鍐呭涓嶅悓锛夛紝骞跺悓姝ユ埅鏂?
duration / phoneme / note_pitch / note_type / f0锛屾渶鍚庢寜
`frames = int(sum(duration) * sr / hop)` 绮剧‘瀵归綈銆?

鐜版湁绛夐暱鐢ㄤ緥鍦?`build/eq`锛歱rompt 321 甯с€乼arget 321 甯э紙T=642锛孡=321锛夈€?

```powershell
python tools/make_equal_length_case.py `
  --prompt build/ref2/prompt_meta.json `
  --target build/ref2/target_meta.json `
  --out    build/eq/target_meta.json
python tools/ref_svs.py --checkpoint <model.pt> `
  --phoneset build/eq/phone_set.json --prompt-meta build/eq/prompt_meta.json `
  --target-meta build/eq/target_meta.json --prompt-wav build/eq/prompt_24k.wav `
  --out-dir build/eq --stage all --steps 32 --cfg 3 --vel-steps 32
```

### 璇ョ敤渚嬩笂鐨勫鎷嶅€间笌鍚箟锛團16 鏉冮噸锛孷ulkan锛?

| 鎸囨爣 | 鍊?|
|---|---|
| reference_mel | 1.00000000 |
| conditioning | 0.99999962 |
| vel_cond / vel_uncond | 0.99999804 / 0.99999845 |
| 鍗曟 latent锛坈pp.xt0 vs ref xt_1锛?| 0.999999锛坢ax 1.2e-3锛墊
| 32 姝?mel | 0.595 |

**32 姝?mel 瀵逛笉涓婁笉鏄?bug銆?* 閫?step 杩借釜锛?

```
step 0: 1.000000   max 1.2e-3
step 1: 0.999626   max 1.5e-1
step 2: 0.998755
step 5: 0.992007
step 8: 0.973676
step16: 0.854733
step25: 0.706749
```

璇樊鎸夌害 1.35脳/姝?鍑犱綍澧為暱銆傚崟姝?velocity 鐨?max_abs锛堢害 1.5e-2锛夊湪 32 姝ラ噷
琚斁澶?~1.6e4 鍊嶏紝浠讳綍涓庡弬鑰冨疄鐜颁笉閫愪綅涓€鑷寸殑浠ｇ爜閮戒細杩欐牱銆?*鎵€浠ヨ法璇█瀵规媿
鍙兘鐢?*锛氬崟姝?velocity銆佸墠 2鈥? 姝ョ殑 latent銆佷互鍙?conditioning/mel 鍓嶇锛?
闀胯窇鐨勭ǔ瀹氭€х敤銆屽悓瀹炵幇涓嶅悓閰嶇疆 A/B銆嶆潵璇勪及锛屼笉瑕佺敤涓?Python 鐨?cosine銆?

锛堝悓鐞嗭紝`--steps 2` 鐨?post-sample 瀵规瘮涔熸病鏈夋剰涔夛細鍙傝€冭嚜韬?step0鈫抯tep1 鐨?
cosine 鍙湁 0.344锛宧=0.5 鐨?Euler 姝ユ湰韬氨鏄彂鏁ｇ殑銆傦級

---

## 鎬ц兘鍓栨瀽锛圴ulkan锛孎16 鏉冮噸锛孴=2869锛? 姝ョ疮璁★級

`GGML_VK_PERF_LOGGER=1` 鐨勮緭鍑猴紝鎸夎€楁椂鎺掑簭锛?

| 绠楀瓙 | 璋冪敤 | 绱 碌s | 鍗犳瘮 | 鍚炲悙 |
|---|---|---|---|---|
| FLASH_ATTN_EXT | 22 | 513014 | **47.5%** | 5783 GFLOPS |
| MUL_MAT (4096x5738x1024) | 45 | 186552 | 17.3% | 11605 GFLOPS |
| MUL_MAT (1024x5738x4096) | 23 | 108891 | 10.1% | 10166 GFLOPS |
| MUL_MAT (1024x5738x1024) | 88 | 102215 | 9.5% | 10355 GFLOPS |
| ROPE | 44 | 28416 | 2.6% | 鈥?|
| MUL_MAT (128x5738x4096) | 1 | 9754 | 0.9% | 617 GFLOPS |
| RMS_NORM | 45 | 7949 | 0.7% | 鈥?|
| MUL_MAT (45056x1x1024) | 1 | 5208 | 0.5% | 鈥?|
| 鍚堣 | | 1.080e6 | | |

**涓や釜缁撹锛?*

1. matmul 宸茬粡璺戝湪 10鈥?1 TFLOPS锛屾棩蹇楅噷绫诲瀷鍏ㄦ槸 `f16`銆備篃灏辨槸璇?**Vulkan 鍚庣
   宸茬粡鍦ㄦ妸 F32 婵€娲昏嚜鍔ㄨ浆 F16 鍐嶈繘 matmul**
   锛坄ggml-vulkan.cpp:9163`锛歚coopmat2 && src1->type==GGML_TYPE_F32` 鍗冲垽涓?
   `y_non_contig` 骞惰浆鎹級銆傚洜姝ゃ€屾樉寮?F16 婵€娲汇€嶅 matmul 娌℃湁棰濆鏀剁泭锛?
   鑳藉奖鍝嶇殑鍙湁 rope / norm / 娈嬪樊娴侊紝鍚堣绾?3%銆?
2. 鐪熸鐨勭摱棰堟槸 **flash attention锛?7.5%锛?*锛屼笖瀹冨彧鏈?5783 GFLOPS锛?
   涓嶅埌 matmul 鐨勪竴鍗娾€斺€旇繖鏄?M3 鐨勯瑕佺洰鏍囥€?

---

## attention锛氫负浠€涔堝崰 47.5%锛屼互鍙婃€庝箞闄嶄笅鏉?

### 璇婃柇

涓ゆ潯 CFG lane 琚瀺杩?*涓€鏉?2T 闀跨殑搴忓垪**锛岃€?attention 鏄?O(N虏)锛?

| | FLOPs / 灞傦紙T=2869, hidden=1024锛?|
|---|---|
| attention锛堣瀺鍚?2T锛?| `4路(2T)虏路hidden` = 135 GFLOP |
| matmul | `2路(2T)路(4路1024虏 + 3路1024路4096)` = 193 GFLOP |

鈫?attention 鍗?41%锛屼笌瀹炴祴 47.5% 鍚诲悎銆?

**杩欎笉鏄疄鐜颁綆鏁堛€?* gsv.cpp 閲?attention 鍙崰 20% 鏄洜涓哄簭鍒楃煭寰楀鈥斺€斾簩娆￠」
杩樻病璧锋潵銆傛寜鍚屾牱鐨?hidden 浼扮畻锛孨鈮?00 鏃?attention 鍗犳瘮浼氭帀鍒?~6%銆?

### 淇硶锛歛ttention 鐢?batch=2 鑰屼笉鏄瀺鍚堝簭鍒?

涓ゆ潯 lane 鏈潵灏变笉浜掔浉 attend锛坢ask 宸茬粡闃绘柇浜嗚法 lane锛夛紝鎵€浠?*铻嶅悎瀵?attention
姣棤蹇呰**銆傛墍鏈夌嚎鎬х畻瀛愶紙matmul / norm锛夋槸 O(N)锛岃瀺鍚堟槸鍏嶈垂鐨勶紝淇濇寔涓嶅彉锛?
鍙妸 attention 鎷嗘垚 `batch=2 脳 T`锛?

```
q/k/v  {1024, 2T}  ->  reshape {64,16,2T,1}  ->  RoPE锛堥渶瑕?2T 鐨?pos 鍚戦噺锛?
                                                 涓ゆ潯 lane 鐨?pos 鏂滃潯涓嶅悓锛?
                   ->  reshape {64,16,T,2}   锛坙ane-major锛屾櫘閫?reshape 灏辨槸姝ｇ‘鍒囧垎锛?
                   ->  permute {64,T,16,2}
                   ->  flash_attn_ext(q,k,v, mask{T,T,1,2})
                   ->  {64,16,T,2}  宸茬粡鏄?(hd,heads) 鐩搁偦锛岀洿鎺ュ睍骞虫垚 {1024,T,2}
                   ->  o_proj -> reshape {1024,2T}
```

mask 涔熶粠 `{2T,2T}` 鍙樻垚 `{T,T,1,2}`锛堟瘡 lane 涓€涓钩闈級锛?
- lane 0锛氬叏闆讹紝鏍规湰涓嶉渶瑕?mask
- lane 1锛氬墠缂€鍒楃疆 -inf

mask 鏄惧瓨 65.8 MB 鈫?32.9 MB銆?

**鍧?*锛歚ggml_flash_attn_ext` 鐨勮緭鍑?*宸茬粡鏄?* `{hd, heads, n_q, batch}`銆傛垜涓€寮€濮?
澶氬啓浜嗕竴娆?`permute(0,2,1,3)`锛屽鑷?`(hd, heads)` 涓嶅啀鐩搁偦銆佸睍骞虫垚 kHidden 鏃堕敊浣嶏紝
velocity 鐩存帴鎺夊埌 0.90/0.83銆?

### 瀹炴祴

| | fused锛堟棫锛?| batched锛堟柊锛?|
|---|---|---|
| FLASH_ATTN_EXT / 姝?| 22 脳 23319 碌s = **513 ms** | 22 脳 15732 碌s = **346 ms**锛?33%锛墊
| FA 鍚炲悙 | 5783 GFLOPS | 4286 GFLOPS |
| 鏁翠釜 step 鐨?GPU 鏃堕棿 | 1080 ms | **831 ms**锛?23%锛墊
| 32 姝?wall锛堜氦閿?A/B锛? 娆′腑浣嶆暟锛墊 30.3 s | **28.9 s锛?4.6%锛?* |

**wall 鍙檷 4.6% 鑰屼笉鏄?23%**锛歜atch=2 鏃?FA 鐨勫崟璋冪敤鏁堢巼涓嬮檷锛?286 vs 5783
GFLOPS锛夛紝鍚冩帀浜嗕竴閮ㄥ垎鏀剁泭銆傛暟瀛︾粨鏋滃畬鍏ㄧ瓑浠凤細
- velocity 0.99999584 / 0.99999266锛堟棫 0.99999583 / 0.99999276锛?
- 绛夐暱鐢ㄤ緥 velocity 0.99999804 / 0.99999843锛堟棫 0.99999804 / 0.99999845锛?
- vocos_spec 0.99997370 / waveform 0.99992521锛堜笌鏃у€奸€愪綅鐩稿悓锛?

淇濈暀浜?`--fused-attn` 浣滀负 A/B 瀵圭収锛堝畠浠嶈兘澶嶇幇鏃ф暟瀛楋級锛?
`--explicit-attn` 浣滀负鏄惧紡 attention 鍙傝€冨疄鐜般€?

### 杩樻湁澶氬皯绌洪棿

- 鐪熸鐪佷笉鎺夌殑锛歂=T=2869 鐢辩畻娉曞喅瀹氾紝attention 鐨?2路T虏 椤规槸纭垚鏈€?
- 鍙瘯鐨勶細**lane 0 鐨?FA 涓嶉渶瑕?mask**鈥斺€斿彲浠ユ媶鎴愪袱娆¤皟鐢紙lane0 鏃?mask銆?
  lane1 甯?mask锛夛紝鐪佹帀 lane0 姣忓眰鐨?mask 璇诲彇銆傞鏈熸敹鐩婁釜浣嶆暟鐧惧垎姣斻€?
- lane 1 鐨勫簭鍒楅噷鍓嶇紑閮ㄥ垎鏄函娴垂锛堣 mask 鎺夛級锛岃嫢鑳藉彧璺戝畠鑷繁鐨?L 涓?token
  鍙互鍐嶇渷 鈥斺€?浣嗕袱鏉?lane 闀垮害涓嶅悓灏辨棤娉?batch锛岄渶瑕佷袱娆¤皟鐢ㄣ€?

---

### 杩涗竴姝ワ細鍘绘帀 mask锛屽苟涓斾笉鍐嶈绠?lane 1 鐨勫墠缂€锛堝綋鍓嶉粯璁わ級

lane 1锛坲ncond锛夌殑搴忓垪鍏跺疄鏄?`[zeros(鍓嶇紑) | latent]`锛岃€屽弬鑰冮噷鐨?uncond 鍒嗘敮
**鏍规湰娌℃湁鍓嶇紑**鈥斺€斿畠鐨勫墠缂€ hidden state 绠楀嚭鏉ュ彧鏄负浜嗚 mask 鎺夈€傛墍浠ワ細

- lane 0锛歵okens `[0, T)`锛屽叏鍙 鈫?**涓嶉渶瑕?mask**
- lane 1锛歵okens `[T+P, 2T)`锛堝彧鍙?target 鍖洪棿锛夆啋 **涓嶉渶瑕?mask**

涓ゆ flash-attention 璋冪敤閮戒紶 `mask == nullptr`锛宲rofile 閲屾樉绀轰负 `m(0,0,0,0)`銆?
mask 寮犻噺锛堟棤璁烘槸 `{2T,2T}` 杩樻槸 `{T,T,1,2}`锛?*瀹屽叏涓嶅瓨鍦ㄤ簡**銆?

lane 1 鐨勫墠缂€鍖洪棿鍦?attention 杈撳嚭閲屽～ 0锛堜粠 lane 0 鐨勮緭鍑?scale(路,0) 娲剧敓锛?
閬垮厤鐢ㄦ湭鍒濆鍖栧唴瀛橈級锛岀劧鍚庝笌 lane 0 鐨勮緭鍑恒€乴ane 1 鐨?target 杈撳嚭鎷煎洖
`{kHidden, 2T}`锛屽彧鍋氫竴娆?`o_proj`銆?

attention FLOPs 浠?`2路T虏` 闄嶅埌 `T虏 + L虏`锛圱=2869, L=2548 鏃?-10.6%锛夛紝
鍐嶅姞涓婃棤 mask 鐨勬敹鐩娿€?

| | fused | batched + mask | **split + maskless锛堥粯璁わ級** |
|---|---|---|---|
| FLASH_ATTN / 姝?| 513 ms | 346 ms | **302 ms**锛坙ane0 169 + lane1 133锛墊
| 鏁翠釜 step 鐨?GPU 鏃堕棿 | 1080 ms | 831 ms | **745 ms** |
| 32 姝?wall锛堝悓鎵规浜ら敊锛屼腑浣嶆暟锛墊 34.0 s | 鈥?| **25.5 s锛?25%锛?* |

锛坄batched + mask` 閭ｄ竴鍒楁槸鍦ㄥ畠鑷繁閭ｆ壒閲屾祴寰?-4.6% vs fused锛涜法鎵规缁濆鍊间笉鍙瘮锛?
鍙湁鍚屾壒娆′氦閿欐暟鎹湁鏁堛€傦級

**绱**锛歴tep GPU 鏃堕棿 1080 鈫?745 ms锛?*-31%**銆?

鏁板€肩瓑浠锋€э紙涓?split 涔嬪墠鐨?batched 鐗堥€愰」瀵规瘮锛夛細
- velocity `0.99999585 / 0.99999282`锛堟棫 `0.99999584 / 0.99999266`锛?
- 绛夐暱鐢ㄤ緥 `0.99999804 / 0.99999840`锛堟棫 `0.99999804 / 0.99999843`锛?
- vocos_spec `0.99997370`銆亀aveform `0.99992521` 鈥斺€?**閫愪綅鐩稿悓**

鍓╀笅鐨勭┖闂村凡缁忎笉澶氾細attention 鐜板湪鍗?745 ms 閲岀殑绾?40%锛岃€岄偅 302 ms 鍩烘湰鏄?
`T虏 + L虏` 鐨勭‖鎴愭湰銆傝嫢瑕佸啀闄嶅彧鑳芥敼绠楁硶锛堜緥濡傚噺灏?Euler 姝ユ暟銆佹垨瀵?uncond 鍒嗘敮
鐢ㄦ洿浣庣簿搴︼級锛屼笉鍐嶆槸 kernel 灞傞潰鐨勯棶棰樸€?

---

## RoPE锛氫负浠€涔堟參锛屼互鍙婅兘涓嶈兘鏁?

### 鍏堟緞娓呬竴涓鏄撹浼氱殑鐐?

`adaptive_rms_norm(h) 鈫?q_proj 鈫?rope` 閲?norm 鍜?rope 涔嬮棿闅旂潃涓€涓?matmul锛?
杩?*灏辨槸鏍囧噯 attention 鐨勬牱瀛?*鈥斺€擱oPE 浣滅敤鍦ㄦ姇褰卞悗鐨?q/k 涓婏紝浠讳綍鏍囧噯瀹炵幇閮?
濡傛銆俫gml-vulkan 閲岄偅涓?`{RMS_NORM, MUL, ROPE}` 铻嶅悎鏄粰 **QK-norm 鏋舵瀯**
锛圦wen3 閭ｇ鎶曞奖鍚庡 q/k 鍐嶅仛涓€娆?norm锛夌敤鐨勶紱SoulX-Singer 娌℃湁 QK-norm锛?
杩欎釜铻嶅悎鏈潵灏变笉閫傜敤銆?

### 鐪熸鐨勭摱棰堬細workgroup 褰㈢姸

`rope_head.glsl`:

```glsl
layout(local_size_x = 1, local_size_y = 256, local_size_z = 1) in;
```

shader 鐢?**x = 涓€琛岋紝y = head_dim 鐨?pair 绱㈠紩**锛坄i0 = 2*y`锛夈€傝€?
`n_dims = head_dim = 64` 鈫?鍙湁 32 涓?pair銆傛墍浠ワ細

- y 缁达細1 涓?workgroup 256 绾跨▼锛屽彧鏈?32 涓湁鐢?鈫?**87.5% 绌鸿浆**
- 姣忎釜 workgroup 鍙惉 1 琛?= 256 B锛堣 + 鍐?512 B锛?

璋冨害鏈韩鏄鐨勶紙`ggml-vulkan.cpp:11982-11993` 鏈夌壒鍒わ紝`elements =
{32768, ne00, z}`锛屾病鏈?launch 娴垂锛夛紝**娴垂绾补鏉ヨ嚜 workgroup 褰㈢姸涓?
head_dim 涓嶅尮閰?*銆傛敼杩欎釜瑕?fork 涓婃父 shader銆?

瀹炴祴鏈夋晥甯﹀锛歚44 脳 91808` 涓?workgroup 脳 512 B 鈮?2.07 GB/姝?梅 24.5 ms 鈮?
**84 GB/s**锛堝崱鏈?~448 GB/s锛夈€?

### 鑳藉仛鐨勫皬鏀硅繘锛歩n-place

`ggml_rope_ext_inplace`锛氬啓鍥炶惤鍦ㄥ垰璇昏繃鐨勫悓涓€鎵?cache line锛堜竴琛?256 B锛?
瀹屽叏鍦?cache 閲岋級锛屼笉鐢ㄥ啀娴佸嚭涓€涓嫭绔?buffer銆?

| | 涔嬪墠 | in-place |
|---|---|---|
| ROPE / 姝?| 44 脳 557鈥?45 碌s = 24.5鈥?8 ms | **44 脳 ~470 碌s = 20.7 ms锛?15%锛?* |
| 鍗?step 姣斾緥 | 3.3% | **2.8%** |

鏁板€间笉鍙橈紙velocity `0.99999584 / 0.99999282`锛屾敼鍓?`0.99999585 / 0.99999282`锛夈€?
q / k 鍦?rope 涔嬪悗涓嶅啀浣跨敤锛屽埆鍚嶅畨鍏ㄣ€?

**浣嗚繖鏉¤矾鐨勫ぉ鑺辨澘寰堜綆**锛氬氨绠?rope 瀹屽叏鍏嶈垂涔熷彧鏈?2.8%銆?

### 鏇村€煎緱鍋氱殑鏄缉灏忚瀺鍚堝簭鍒?

lane 1 鐨勫墠缂€鍖洪棿鐜板湪鍦?attention 閲屽凡缁忎笉绠椾簡锛屼絾**铻嶅悎搴忓垪浠嶆槸 2T**锛屾墍浠?
閭?P 涓?token 鐨?q/k/v 鎶曞奖銆乬ate/up/down銆乶orm銆乺ope 鍏ㄥ湪绌鸿浆銆?
鎶婅瀺鍚堥暱搴︿粠 `2T` 鏀规垚 `T + L`锛?

| | 鐜板湪 | T+L |
|---|---|---|
| 搴忓垪闀垮害锛圱=2869, L=2548锛墊 2T = 5738 | **5417锛?5.6%锛?* |
| matmul锛?16 ms/姝ワ級| 鈥?| -23 ms |
| rope锛?0.7 ms/姝ワ級| 鈥?| -1.2 ms |
| 鍚堣 | 鈥?| **绾?-25 ms/姝?鈮?-3.3%** |

椤哄甫杩樿兘绠€鍖?`pred` 鐨勫垏鐗囷紙lane 1 鏁存灏辨槸 target锛夈€傝繖鏄粨鏋勬€ф敼鍔紙鏀?`N`
鐨勫畾涔夈€乧ond 鏋勯€犮€乺ope_pos銆乭ead 鍒囩墖锛夛紝闇€瑕侀噸璺戝叏閮ㄥ鎷嶃€?

---

## 鍙傝€?gsv.cpp 鐨勪紭鍖栵紙杩涜涓級

`_research/gsv.cpp`锛坄KakaruHayate/gsv.cpp`锛孏PT-SoVITS v5 鐨?ggml 瀹炵幇锛屽悓 owner锛?
閲屾湁涓変釜鍙€熼壌椤癸紝鎸夋敹鐩婃帓搴忥細

### 1. uncond 澶嶇敤锛堝凡瀹炵幇绠＄嚎锛?*榛樿鍏抽棴锛屾湁 bug 寰呬慨**锛?

`gsv_dit.cpp:1452-1467`锛歱os 鍒嗘敮姣忔蹇呯畻锛宯eg 鍙湪鍋舵暟姝ョ畻锛屽鏁版
澶嶇敤锛坄ur=1`锛夋垨绾挎€у鎺?`neg_k = 2*neg[k-1] - neg[k-2]`锛坄ur=2`锛夈€?
瀹冭嚜宸辩殑瀹炴祴锛坄docs/benchmark.md:80-81`锛夛細

| 妗ｄ綅 | mel relL1 | mel corr | DiT 鑰楁椂 |
|---|---|---|---|
| `uncond_reuse=1` | 4.2e-3 | 0.99999 | -30% |
| `uncond_reuse=2` | 2.6e-3 | 0.99999 | -28% |

**鏈粨搴撳凡瀹炵幇**锛氭柊澧?`GraphMode::Pos`锛堝彧鍚?lane 0 鐨?T 闀垮害鍥撅級+
`--uncond-reuse N` + 閲囨牱寰幆閲岀殑濂囧伓璋冨害銆?

**浣嗘槸鏈?bug**锛歚SVS_CHECK_POS=1` 鎵撳紑鏍￠獙鍚庯紝pos 鍥剧殑 lane 0 涓?full 鍥?
lane 0 **涓嶄竴鑷?*锛?

```
[check-pos] step=1 max|lane0 diff|=2.200e+00
[check-pos] step=3 max|lane0 diff|=5.958e+00
```

宸叉牳瀵硅繃娌￠棶棰樼殑椤癸細铻嶅悎搴忓垪鐨?lane-major 鍒囧垎銆乺ope 浣嶇疆锛坙ane 0 鐨?
ramp 灏辨槸 `rope_pos_[0..T)`锛夈€乧ond 鏋勯€犮€乣attn_one(0, T)` 鍒囩墖銆?
`end_layer`锛堟浘閿欏湪 `(mode==Full) ? kLayers : fn_blocks`锛孭os 鍙窇浜?2 灞傦紝
宸蹭慨锛夈€佸眰鍐呯畻瀛愰兘鏄€?token 鐙珛鐨勩€?*鍓╀笅鏈畾浣嶃€?*

瀹炴祴澶嶇敤璐ㄩ噺锛? 姝ワ級锛歚ur=1` cosine 0.848 / relL1 1.02锛沗ur=2` 0.772 / 0.76銆?
杩滃樊浜?gsv.cpp 鐨?4e-3 鈥斺€?浣嗘棦鐒?pos 鍥炬湰韬氨涓嶅锛岃繖浜涙暟瀛椾笉鍙嶆槧澶嶇敤鏈韩
鐨勪唬浠枫€?

**褰撳墠鐘舵€?*锛歚uncond_reuse` 榛樿 0锛堝叧闂級锛岄粯璁よ矾寰勫鎷嶄笉鍙楀奖鍝嶃€?

### 2. DBCache 鐨?`max_accum` + `downsample`锛堟湭鍋氾級

`gsv_dit.h:29-37` 鐨勫畬鏁村弬鏁拌〃閲屾湁鎴戜滑娌℃湁鐨勪袱椤癸細
- `dbcache_max_accum`锛氱疮绉畫宸槇鍊硷紝闃叉杩炵画鍛戒腑璁╄宸疮绉?
- `dbcache_downsample`锛堢敓浜у€?4锛夛細Fn 娈嬪樊缂撳啿鐨勬椂闂翠笅閲囨牱

瀹冪殑鐢熶骇閰嶇疆鏄?`Fn=8, threshold=0.02, warmup=8, downsample=4`锛屽懡涓巼 26.6%銆?

### 3. ggml-audio-patch 鐨勮瀺鍚堢畻瀛愶紙鏈仛锛?

`patches/0001-ggml-audio-patch-port-on-llamacpp.patch`锛?27 KB锛夈€傛彁渚?
`ggml_layernorm_affine`锛坄norm 鈫?add 鈫?mul 鈫?add` 鈫?1 鑺傜偣锛夈€?
`ggml_add_act`锛坆ias+婵€娲伙紝鍚?mish锛夈€乣conv_pos`锛?*閮藉甫 Vulkan shader**
锛圕I 鐢?lavapipe 瑕嗙洊锛宍test_add_act.cpp` max|diff| 2.4e-7锛夈€?
瀹冨鑷繁鐨?DiT 瀹炴祴 -12.6%銆?

> 鏇存 M0 闃舵鐨勮皟鐮旂瑪璁帮細褰撴椂璁般€孲upertonic 铻嶅悎绠楀瓙娌℃湁 Vulkan shader锛?
> 涓嶅€煎緱鍥炵Щ銆嶏紝杩欐槸閿欑殑銆?

瀵规垜浠殑棰勬湡鏀剁泭鏈夐檺锛歚adaptive_rms` 鍙湁 `rms_norm 鈫?mul` 涓ゆ锛岃€?
ggml-vulkan 鑷韩鏈?RMS_NORM+MUL 铻嶅悎锛宲erf log 閲?45 娆?RMS_NORM 鍚堣 7.7 ms/姝ャ€?

### 涓嶉€傜敤鐨勪竴鏉?

gsv.cpp 鐨?RoPE **鍙綔鐢ㄤ簬 head 0**锛坄// RoPE (鍙綔鐢ㄤ簬 head 0 = q/k 鐨勫墠 64 缁?`锛夛紝
鎵€浠ュ畠璇寸殑銆孯oPE fusion -12.6%銆嶅叾瀹炰富瑕佹潵鑷?adaLN 铻嶅悎銆係oulX-Singer 鏄叏澶?
RoPE锛岄偅鏉＄粡楠屼笉閫傜敤銆?

---

### 1. uncond 澶嶇敤锛?*宸插疄鐜帮紝璐ㄩ噺涓嶅彲鎺ュ彈锛岄粯璁ゅ叧闂?*锛?

涓や釜鐙珛缁撹锛?

**(a) 椤哄甫淇帀涓€涓湡 bug锛堟湁浠峰€硷紝宸叉彁浜わ級**

`x`锛坢el 搴忓垪锛夊師鏉ユ槸鍦ㄥ浘鍐呯敤涓変釜 leaf锛坄ref` / `lat` / `scale(ref,0)`锛夊姞涓ゆ
`ggml_concat` 鎷煎嚭鏉ョ殑銆傚姞涓婄浜屽紶鍥句箣鍚庯紝**full 鍥剧殑 lane 0 鍓嶇紑璇诲洖鏉ユ槸鏃犲叧
甯搁噺**锛坄x[0]=0.2697`锛岃€屽弬鑰?mel 鐨勯鍊煎簲鏄?`-0.9631`锛夛紝pos 鍥惧弽鑰屾槸瀵圭殑锛?
鍗充娇鍦?compute 鍓嶉噸鏂颁笂浼?`ref` 涔熶笉鏀瑰彉缁撴灉銆傝繖鏄湰椤圭洰绗笁娆￠亣鍒?
arena lifetime 闂锛堝墠涓ゆ鏄?conditional `rm_out` 瀵艰嚧 cos 0.87锛夈€?

淇硶锛?*鍦?host 绔嫾濂?`{kMelDim, NF}` 鍐嶄綔涓哄崟涓€杈撳叆涓婁紶**銆傞『甯︾渷鎺?
姣忔 2 涓?`concat` + 1 涓?`scale` 绠楀瓙锛屽苟褰诲簳娑堥櫎 leaf 鐢熷懡鍛ㄦ湡鐨勪緷璧栥€?

淇ソ鍚?`SVS_CHECK_POS` 鎵€鏈夋帰閽堜弗鏍煎綊闆讹細

```
[check-pos] step=1 x=0.000e+00 c=0.000e+00 embed=0.000e+00 layer0=0.000e+00
```

鍗?**Pos 鍥剧殑 lane 0 涓?full 鍥鹃€愪綅涓€鑷?*銆傞粯璁よ矾寰勫畬鍏ㄤ笉鍙?
锛坴ocos_spec 0.99997370 / waveform 0.99992521 / 绛夐暱 vel 0.99999804 / 0.99999840锛夈€?

**(b) 澶嶇敤鏈韩鍦ㄦ垜浠ā鍨嬩笂涓嶅彲鐢?*

32 姝ワ紝cfg=3锛?

| 妗ｄ綅 | cosine | relL1 | 澧欓挓 |
|---|---|---|---|
| `ur=1`锛堟部鐢級| 0.975903 | 2.40e-1 | -2.3% |
| `ur=2`锛堢嚎鎬у鎺級| 0.875712 | 5.43e-1 | -2.6% |

gsv.cpp 鎶ョ殑鏄?relL1 4.2e-3 / corr 0.99999 鈥斺€?鎴戜滑宸簡绾?50 鍊嶃€?
涓や釜鍏抽敭鐜拌薄锛?

- **澶栨帹锛坲r=2锛夋瘮娌跨敤锛坲r=1锛夋洿宸?* 鈫?neg 閫熷害鍦ㄧ浉閭绘涔嬮棿鍙樺寲澶揩锛?
  绾挎€у鎺ㄤ細杩囧啿銆俫sv.cpp 鐨?ur=2 鏇翠紭锛岃鏄庡畠鐨?neg 鏇村钩婊戯紙妯″瀷/cfg 涓嶅悓锛夈€?
- 澧欓挓鍙揩 2.3%锛屼絾 profile 鏄剧ず pos 姝?*纭疄鍙仛浜嗕竴鍗?matmul**
  锛坄m=1024 n=2869 k=1024: 88 脳 500.8 碌s`锛宖ull 姝ュ悓褰㈢姸 `n=5738` 绾?1000 碌s/娆★級锛?
  22 灞備篃閮借窇浜嗐€備袱鑰呯煕鐩撅紝鏈В閲婏紱浣嗘棦鐒惰川閲忓凡缁忎笉鍙帴鍙楋紝閫熷害鏁板瓧涓嶅奖鍝嶇粨璁恒€?

**缁撹**锛歡sv.cpp 鐨勩€屽浐瀹氬鍋惰皟搴︺€嶄笉鑳界洿鎺ユ惉鍒版垜浠繖閲屻€傝嫢瑕佺户缁紝闇€瑕佸儚
DBCache 涓€鏍峰姞**闂ㄦ帶**锛堟寜 neg 鐩搁偦姝ュ彉鍖栭噺鍐冲畾鏄惁澶嶇敤锛夛紝鎴栬€呭彧鍦?
銆宯eg 鍙樺寲灏忋€嶇殑姝ュ鐢ㄣ€傝繖宸茬粡涓嶆槸涓€琛屾敼鍔紝灞炰簬鏂拌璁°€?

`--uncond-reuse N` 淇濈暀锛堥粯璁?0锛夛紝`SVS_CHECK_POS=1` 淇濈暀浣滀负鍥炲綊鎺㈤拡銆?

---

## 鍥句紭鍖栫己鍙ｏ紙鐢ㄦ埛鍏虫敞鐐癸級

### 缂哄彛 鈶狅細`cond_mlp` 姣忔閲嶇畻
audio.cpp 鐨?`dit.cpp:479-481` 鎶婂畠缂栬繘姣忔鐨勫浘锛屼絾 32 姝ヤ腑瀹屽叏涓嶅彉锛?
```
姣忔娴垂 鈮?103 GFLOP  鈫?32 姝?鈮?3.3 TFLOP锛堝崰 DiT 鎬婚噺 2.7%锛?
```
**鏈疄鐜?*锛氬彧鍦?`prepare()` 绠椾竴娆★紝瀛樿繘 persistent tensor `cond_proj`銆?

### 缂哄彛 鈶★細44 涓?AdaRMSNorm scale 鎶曞奖
22 灞?脳 2 涓?1024脳1024 GEMM/姝ャ€?*鏈疄鐜?*鎵撳寘鎴愬崟涓?
`{1024, 45056}` modulation bank锛宲er-step 鍙渶 1 娆?GEMM銆?
杩欐槸 DiT 2 姝ヤ粠 25.2 s 鈫?6.6 s 鐨勪富瑕佹潵婧愩€?

### 涓嶅睘浜庣己鍙ｏ紙纭疄姣忔鍙樺寲锛屽繀椤婚噸绠楋級
- timestep embedding锛堜緷璧?t锛?
- 鍚勫眰 AdaRMSNorm scale 鐨勫簲鐢紙渚濊禆 t锛?
- Fn / Mn / Bn block锛堜緷璧?xt锛?

---

## DBCache锛團nB0 + TaylorSeer 涓€闃讹級

### 鏈€缁堣璁?

姣忔**鍙窇涓€寮犲浘**锛?

| 鍥?| 鍐呭 | 鏃舵満 |
|---|---|---|
| `g_full` | embed 鈫?22 灞?鈫?head锛岄澶栬緭鍑?`rm = hm - hf` | 鏈懡涓 |
| `g_cached` | embed 鈫?鍓?`fn` 灞?鈫?`h += rm_pred` 鈫?head | 鍛戒腑姝?|

`fn_blocks = 2`锛團n锛夈€侭n = 0锛屾墍浠ユ病鏈夊熬閮ㄥ浐瀹氬潡銆?

**鍛戒腑鍒ゅ畾鏄欢杩熶竴姝ョ殑**锛屽熀浜庝笂涓€姝ョ殑 velocity 鍙樺寲鐜囷細
```
d = 危|v_n - v_{n-1}| / 危|v_{n-1}|    锛堜袱涓?CFG lane 閮借 < 闃堝€硷級
```
涔嬫墍浠ュ欢杩燂細鏃╂湡鐨勮璁℃槸姣忔鍏堣窇涓€寮?`g_fn` 鎺㈤拡鍥惧啀璺戜富鍥撅紝浣?*鍚屼竴璁惧涓?
杩炵画璁＄畻涓ゅ紶鍥句細浜掔浉骞叉壈**锛? 鍛戒腑鏃朵粛鍋忕鍩虹嚎 4.9锛夈€傛敼鎴愭瘡姝ヤ竴寮犲浘鍚?
璇ラ棶棰樻秷澶便€?

**閿氱偣鍏ㄥ湪 host 渚?*锛氬彧鍦ㄥ懡涓涓庤澶囦氦鎹?`rm_pred`锛?3.5 MB锛夛紝閬垮厤浠讳綍
`ggml_cpy` 璺ㄥ浘浼犻€掋€?

TaylorSeer 涓€闃讹細`rm_pred(lane l) = rm_anchor[l] + k * rm_delta[l]`锛?
`k = step - anchor_step`锛宍rm_delta` 浠呭湪 full 姝ユ洿鏂帮紙闄や互 full 姝ラ棿闅旓級銆?

### 宸查獙璇佺殑绛変环鎬?

| 妫€鏌?| 缁撴灉 |
|---|---|
| 8 姝ワ紝0 鍛戒腑 vs 鍩虹嚎锛坒lash锛?| cosine **0.99997085**锛宮ax 0.103 |
| 8 姝ワ紝0 鍛戒腑 vs 鍩虹嚎锛堟樉寮?attention锛?| cosine 0.99938810锛宮ax 4.04 |
| 鍩虹嚎鑷韩鍣０搴曪紙flash锛? 姝ワ級 | cosine **0.99882215**锛宮ax 1.04 |
| 鍩虹嚎鑷韩鍣０搴曪紙鏄惧紡锛? 姝ワ級 | cosine **0.99997318**锛宮ax 0.082 |

鍗筹細flash 涓?0 鍛戒腑鐨勭紦瀛樿矾寰?*浼樹簬鍩虹嚎鑷韩鐨勮繍琛岄棿鍣０**銆?

### 璐ㄩ噺 / 閫熷害鏉冭　锛?2 姝ワ紝T=2869 / L=2548锛?

娉㈠舰 cosine 浠?*鍩虹嚎鑷韩涓ゆ杩愯鐨?0.748355** 涓哄櫔澹板簳鍙傜収銆?

| 闃堝€?| 鍛戒腑鐜?| 鑰楁椂 | mel cosine | 娉㈠舰 cosine |
|---|---|---|---|---|
| 鍩虹嚎 | 鈥?| 33.7鈥?4.7 s | 鈥?| 0.7484锛堝櫔澹板簳锛墊
| **0.06锛堥粯璁わ級** | 31% | **25.2 s锛?.35脳锛?* | 0.9985 | **0.7299** |
| 0.05 | 18.8% | 29.9 s | 0.9997 | 0.7389 |
| 0.10 | 46.9% | 22.9 s | 0.9833 | 鈥?|
| 0.20 | 62.5% | 17.1 s锛?.2脳锛?| 0.9938 | 0.5740 |

`max_continuous_cached = 3` 鏄?0.20 鍙婁互涓婄殑鐡堕锛?.35 鍛戒腑鐜囦笌 0.20 鐩稿悓锛夈€?
鏀惧鍒?5 鍙 6% 鍛戒腑涓旇川閲忕暐闄嶏紝涓嶅€煎緱銆?

**榛樿 0.06**锛氳川閲忓熀鏈笉鍔ｄ簬杩愯闂村櫔澹帮紝1.35脳 鍔犻€熴€?

### 鐢ㄦ硶

```powershell
--cache                     鍚敤锛堥粯璁ゅ叧闂級
--cache-fn 2                璺宠繃鐨?block 鏁帮紙Fn 涔嬪悗鐨勫眰锛?
--cache-warmup 4            鍓?N 姝ュ己鍒跺叏閲?
--cache-threshold 0.06      velocity 鍙樺寲鐜囬槇鍊?
--cache-max-cont 3          杩炵画鍛戒腑涓婇檺
--explicit-attn             鐢ㄦ樉寮?attention锛堟參銆佸崰 2.1 GB锛屼絾纭畾鎬уソ锛?
```

---

## 宸茬煡闂

### 1. coopmat2 鍦?Turing 涓婇潪纭畾锛堝凡瀹氫綅锛屾棤寤変环淇锛?

**鐜拌薄**锛氬悓涓€鏉″懡浠ら噸澶嶈繍琛岋紝缁撴灉涓嶉€愪綅涓€鑷淬€?

**鎺掓煡杩囩▼**锛? 姝?denoise锛屾瘡缁勮窇 3 娆★級锛?

| 鐜鍙橀噺 | run1 vs run2 | 閫愪綅涓€鑷?|
|---|---|---|
| 鏃狅紙榛樿锛?| 0.99997765 | 鍚?|
| `GGML_VK_DISABLE_COOPMAT2=1` | **1.00000000** | **鏄?* |
| `GGML_VK_DISABLE_ASYNC=1` | 0.99997115 | 鍚?|
| `GGML_VK_SERIALIZE_SUBMISSIONS=1` | 0.99996799 | 鍚?|
| `GGML_VK_DISABLE_FUSION=1` | 0.99997026 | 鍚?|

鈫?鍞竴鍙橀噺鏄?`coopmat2`銆備笌 async 鎻愪氦銆佸懡浠ょ紦鍐蹭覆琛屽寲銆佺畻瀛愯瀺鍚堥兘鏃犲叧銆?

**宸叉帓闄ょ殑涓や釜缁嗗垎鏂瑰悜**锛?

1. *涓嶆槸 split-K*銆侳A 鐨?`split_k` 鍙湪 workgroup 鏁颁笉瓒充互濉弧 GPU 鏃舵墠鍚敤锛?
   鏈」鐩?`gqa_ratio=1` 涓?`Tr=5738`锛宍total_wgs_no_split` 杩滃ぇ浜?
   `shader_core_count*2`锛屾墍浠?`split_k=1`锛宺educe kernel 鏍规湰涓嶅弬涓庛€?
2. *涓嶅彧鏄?FA 鐨?cm2 kernel*銆傝ˉ涓佹妸 Turing 涓婄殑 `FA_COOPMAT2` 寮哄埗闄嶅埌
   `FA_SCALAR`锛堢収鎶勪笂娓稿 `FA_COOPMAT1` 鐨勬棦鏈?workaround锛夛紝琛ヤ竵纭疄鐢熸晥
   锛堟瘡姝?88 娆¤皟鐢級锛屼絾锛?
   - 浠嶇劧涓嶉€愪綅涓€鑷达紙0.99997288锛?
   - 浠ｄ环鏄?**99 s vs 25鈥?0 s**锛團A_SCALAR 鏋佹參锛?

   璇存槑 **coopmat2 鐨?matmul 鏈韩**鍦?Turing 涓婂氨涓嶇‘瀹氾紝FA cm2 鍙槸鎶婂亸宸?
   鏀惧ぇ浜嗐€傝琛ヤ竵宸插洖閫€锛宻ubmodule 淇濇寔绾噣銆?

**鍙栬垗**锛圧TX 2070锛?2 姝ワ紝T=2869 / L=2548锛夛細

| 妯″紡 | 鑰楁椂 | 纭畾鎬?| vel_cond | waveform |
|---|---|---|---|---|
| 榛樿锛坈oopmat2 寮€锛?| 25鈥?1 s | 鍚︼紙~1e-4 鐩稿锛?| 0.99999572 | 0.99992666 |
| `--no-coopmat2` | 73 s锛?.4鈥?.0脳鎱級 | **閫愪綅涓€鑷?* | 0.99999965 | 0.99998179 |

**榛樿淇濈暀 coopmat2**锛堥€熷害浼樺厛锛夛紝`--no-coopmat2` 浣滀负鍙鐜版€?瀵圭収鐢ㄧ殑
閫冪敓閫氶亾銆傛敞鎰忓叧闂悗绮惧害鍙嶈€岀暐濂斤紝璇存槑 cm2 璺緞鍦?Turing 涓婁笉鍙槸涓嶇‘瀹氾紝
绮惧害涔熺暐宸€?

濡傛灉灏嗘潵瑕佹牴娌伙紝闇€瑕佹嬁鍒?`flash_attn_cm2.comp` / `mul_mm_cm2.comp` 鍦?
Turing 涓婄殑鍏蜂綋琛屼负锛堟€€鐤?`coopMatLoadTensorNV` 鐨?tile 灏鹃儴澶勭悊渚濊禆鏈畾涔?
椤哄簭锛夛紝灞炰簬 upstream 闂銆?

### 2. 鍥惧舰灏哄渚濊禆 T
鍥惧湪 `prepare()` 閲屾寜 `total = prompt + target` 甯ф暟鏋勫缓锛屾崲闀垮害闇€瑕侀噸寤?
锛堜細鑷姩澶勭悊锛屼絾浼氭湁涓€娆℃瀯寤哄紑閿€锛夈€?

### 3. `--explicit-attn` 涓庣紦瀛樻ā寮忎笉鍏煎锛堟樉瀛橈級
鏄惧紡 attention 鍗曞浘 arena 2.1 GB锛岀紦瀛樻ā寮忚涓ゅ紶鍥撅紝8 GB 鍗′笂浼?OOM銆?


