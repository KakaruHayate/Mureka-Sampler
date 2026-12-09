# Mureka-Sampler

Scaling the UTAU sampler through pre-trained generative models.

褰撳墠瀹炵幇锛歋oulX-Singer SVS 鎺ㄧ悊锛岀洿鎺ョ敤 ggml + Vulkan銆傝寖鍥村埢鎰忔敹绐勶細

- **DiT** 鈥?22 灞?DiffLlama flow-matching denoiser锛圕FG銆乵idpoint Euler锛?- **Vocos** 鈥?30 鍧?ConvNeXtV2 澹扮爜鍣?+ host 渚?iSTFT
- **DBCache** 鈥?FnB0 鍧楃紦瀛?+ 涓€闃?TaylorSeer 棰勬祴

涓嶅疄鐜颁篃涓嶄緷璧栦换浣曞閮ㄩ澶勭悊妯″瀷锛堜汉澹板垎绂?/ ASR / 闊抽珮鎻愬彇 / SVC锛夈€?
## Status

| 閲岀▼纰?| 鍐呭 | 鐘舵€?|
|---|---|---|
| **M0** | ggml v0.19.0 + Vulkan 鏋勫缓涓庡叏閲忕畻瀛愰獙璇?| **瀹屾垚**锛?6617/16617 绠楀瓙娴嬭瘯閫氳繃锛墊
| **M1** | 绾噣 SVS runtime锛圖iT + Vocos锛夐€愰樁娈靛鎷?| **瀹屾垚** |
| 鈥?| DBCache FnB0 + TaylorSeer 涓€闃?| **瀹屾垚** |
| **M2** | 绮惧害涓庨噺鍖栵細F16 鏉冮噸銆丵8_0 娣峰悎鏉冮噸 | **瀹屾垚**锛團16 婵€娲昏绠楁湭鍋氾級|
| **M3** | Vulkan kernel 绾т紭鍖?| 鏈紑濮?|

### 绮惧害 / 閲忓寲锛圡2锛?
涓夌鏉冮噸鏍煎紡閮芥敮鎸侊紝鐢?`tools/export_svs.py --dtype` 瀵煎嚭銆傚嘲鍊兼樉瀛樹负鏁存潯
娴佹按绾匡紙diT 32 姝?+ Vocos锛夈€俤enoise 涓哄悓鎵规浜ら敊娴嬮噺鐨?3 娆′腑浣嶆暟銆?
| 鏍煎紡 | 鏂囦欢 | 鍔犺浇 | denoise(32) | 宄板€兼樉瀛?| vel_cond | waveform |
|---|---|---|---|---|---|---|
| `f32` | 2818 MB | 3817 ms | 32.8 s | 5337 MiB | 0.99999572 | 0.99992666 |
| **`f16`锛堥粯璁わ級** | **1410 MB** | **2495 ms** | **29.5 s** | **3953 MiB** | **0.99999583** | **0.99992521** |
| `q8` | 801 MB | 1638 ms | 28.6 s | 3425 MiB | 0.99998958 | 0.99945252 |

F16 鏄粯璁わ細浣撶Н鍜屾樉瀛橀兘鍑忓崐锛岄€熷害鎻愬崌绾?10%锛岃€屽鎷嶆寚鏍囦笌 F32 瀹屽叏涓€鑷?锛堝樊寮傚湪鍣０鍐咃級銆?
Q8_0 鍙噺鍖?matmul 鏉冮噸锛圖iT 22 灞?+ Vocos pwconv/head锛夛紝norm/bias/鍗风Н鏍?
embedding 琛ㄤ繚鎸?F16銆傚畠鐨勬樉瀛樻瘮 F16 鍐嶇渷 528 MiB銆佸姞杞藉啀蹇?34%锛屼絾
waveform cosine 浠?0.99993 闄嶅埌 0.99945 鈥斺€?鏄?*鍙祴鐨?*涓嬮檷锛岄€傚悎灏忔樉瀛樺満鏅紝
榛樿涓嶅惎鐢ㄣ€?
```powershell
python tools/export_svs.py --checkpoint <model.pt> --out models/svs-f16.bin --dtype f16
python tools/export_svs.py --checkpoint <model.pt> --out models/svs-q8.bin  --dtype q8
```

### 瀵规媿缁撴灉锛圴ulkan锛屽姣?Python 鍙傝€冿級

| 闃舵 | cosine | max_abs |
|---|---|---|
| reference_mel | 1.00000000 | 1.55e-4 |
| conditioning | 0.99999960 | 1.33e-2 |
| vel_cond | 0.99999586 | 2.4e-2 |
| vel_uncond | 0.99999279 | 4.4e-2 |
| vocos_spec | 0.99997193 | 4.5e0 |
| waveform | 0.99992666 | 1.53e-1 |

### 鎬ц兘锛圧TX 2070锛?2 姝ワ紝T=2869 / L=2548锛?
| 閰嶇疆 | 鑰楁椂 |
|---|---|
| DiT denoise锛堝熀绾匡級 | ~33 s |
| DiT denoise锛圖BCache, 闃堝€?0.06锛?| ~25 s锛?.34脳锛墊
| Vocos | ~2.3 s |

## 鏋勫缓

闇€瑕?Vulkan SDK銆丮SVC 涓?CMake銆?
```powershell
git submodule update --init --recursive
cmake -S . -B build/svs -G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/svs --config Release -j 8
```

## 鏉冮噸

`models/*.bin` 涓嶅湪浠撳簱鍐呫€備粠 SoulX-Singer 瀹樻柟 checkpoint 瀵煎嚭锛堟帹鑽?F16锛夛細

```powershell
python tools/export_svs.py `
  --checkpoint <path-to>/model.pt `
  --out models/svs-f16.bin --dtype f16
```

## 鐢ㄦ硶

```powershell
build/svs/svs_cli.exe `
  --model models/svs-f16.bin `
  --phoneset <dir>/phone_set.json `
  --prompt-meta <dir>/prompt_meta.json --target-meta <dir>/target_meta.json `
  --prompt-wav <dir>/prompt_24k.wav `
  --backend Vulkan0 --stage full `
  --steps 32 --cfg 3 --out out.wav
```

鍚庣鍚嶆槸 `Vulkan0`銆?
DBCache 榛樿鍏抽棴锛?
```
--cache                 鍚敤 FnB0 缂撳瓨
--cache-fn 2            璺宠繃 Mn 鐨?block 鏁帮紙Fn锛?--cache-threshold 0.06  velocity 鐩稿 L1 鍙樺寲闃堝€?--cache-max-cont 3      杩炵画鍛戒腑涓婇檺
--explicit-attn         鐢ㄦ樉寮?attention锛堟洿纭畾鎬э紝浣嗗崰 2.1 GB锛?--no-coopmat2           鍏ㄥ眬鍏抽棴 coopmat2锛堥€愪綅鍙鐜帮紝2.4鈥?.0脳 鎱級
```

## 鍙傝€冨疄鐜颁笌瀵规媿

**鍩哄噯鐢ㄤ緥瑙勫畾锛歚prompt_frames == target_frames`銆?* 鐢?`tools/make_equal_length_case.py` 鎶?target 鎴柇鍒颁笌 prompt 鐩稿悓甯ф暟
锛堜繚鎸佸唴瀹逛笉鍚岋級銆傜幇鏈夌瓑闀跨敤渚嬪湪 `build/eq`锛?21 / 321 甯э級銆?
`tools/ref_svs.py` 鍙敤 torch/numpy 澶嶇幇涓婃父鎺ㄧ悊璺緞锛岄€愰樁娈靛鍑哄紶閲忕敤浜庡鎷嶃€?瀹冨埢鎰忎笉渚濊禆 transformers / diffusers銆?
```powershell
python tools/ref_svs.py --stage all --steps 32 --cfg 3 --vel-steps 32 ...
build/svs/svs_cli.exe ... --ref-dir build/eq --steps 32 --cfg 3
```

**瀵规媿鏂规硶寰堥噸瑕?*锛?2 姝ョ殑 mel 鏃犳硶璺ㄨ瑷€瀵逛笂锛屽洜涓鸿 ODE 鍦?32 姝ラ噷浼氭妸鍗曟
璇樊鏀惧ぇ绾?1.6e4 鍊嶏紙瀹炴祴鎸?1.35脳/姝?鍑犱綍澧為暱锛夈€傛湁鎰忎箟鐨勯敋鐐规槸鍗曟 velocity銆?鍓?2鈥? 姝ョ殑 latent銆佷互鍙?conditioning/mel 鍓嶇锛涢暱璺戠ǔ瀹氭€х敤鍚屽疄鐜颁笉鍚岄厤缃?A/B 璇勪及銆?
鍙﹀ `--stage velocity` 鐨?`t = 0.5 / steps`锛屽繀椤讳笌鐢熸垚鍙傝€冩椂鐨?`--vel-steps`
涓€鑷淬€?
## 宸茬煡闂

**`ggml-vulkan` 鐨?coopmat2 璺緞鍦?Turing锛圧TX 20xx锛変笂闈炵‘瀹氥€?* 鍚屼竴鏉″懡浠?閲嶅杩愯缁撴灉涓嶉€愪綅涓€鑷达紱`GGML_VK_DISABLE_COOPMAT2=1` 鍙彉鎴愰€愪綅涓€鑷达紙瀹炴祴
`identical=True`锛夛紝浠ｄ环鏄?2.4鈥?.0脳 鍙樻參锛?5鈥?1 s 鈫?73 s锛夈€?
鍏抽棴鍚庣簿搴﹀弽鑰岀暐濂斤紝璇存槑 cm2 璺緞鍦?Turing 涓婁笉鍙槸涓嶇‘瀹氾紝绮惧害涔熺暐宸細

| 妯″紡 | 32 姝ヨ€楁椂 | 纭畾鎬?| vel_cond | waveform |
|---|---|---|---|---|
| 榛樿锛坈oopmat2 寮€锛?| 25鈥?1 s | 鍚?| 0.99999572 | 0.99992666 |
| `--no-coopmat2` | 73 s | **閫愪綅涓€鑷?* | 0.99999965 | 0.99998179 |

宸叉帓闄わ細split-K锛堟湰椤圭洰 `split_k=1`锛宺educe 涓嶅弬涓庯級銆乤sync 鎻愪氦銆佸懡浠ょ紦鍐?涓茶鍖栥€佺畻瀛愯瀺鍚堬紝浠ュ強銆屽彧鏈?FA 鐨?cm2 kernel銆嶈繖涓€鍋囪锛堟妸 Turing 涓婄殑
`FA_COOPMAT2` 寮哄埗闄嶇骇鍒?`FA_SCALAR` 鍚庝粛鐒朵笉涓€鑷达紝涓旀參 3脳锛夈€傛墍浠ラ棶棰樺湪
coopmat2 matmul 鏈韩锛屽睘 upstream 鑼冪暣銆?
璇﹁ [NOTES.md](NOTES.md)锛屽叾涓褰曚簡 20 鏉″疄鐜板潙銆佸浘浼樺寲鍒嗘瀽銆佷互鍙?DBCache
涓庢湰娆?coopmat2 鎺掓煡鐨勫畬鏁村疄娴嬫暟鎹€?
## License

MIT 鈥?瑙?[LICENSE](LICENSE)銆?

