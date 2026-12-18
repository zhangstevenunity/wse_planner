// DeepSeek-V4.1-Flash 文本模型，解码一步：每条序列 1 个新 token，上下文 131072。
// 模块结构：
//   - 权重：ml_program.global（只读，#ml_program.extern 表示由运行时提供）；KV 缓存：ml_program.global mutable。
//   - 模型算子：自定义方言 dsv4，未注册方言只能用 MLIR 通用格式 "dsv4.op"(...) {...} : (...) -> (...)。
//   - 每块一个函数：@input、@layer_0 … @layer_39、@output；@decode_step 依次调用，跨层的值走参数与返回值。
//   - 量化值拆成两个张量：载荷 f8E4M3FN（路由专家 f4E2M1FN）+ 缩放 f8E8M0FNU；缩放的 SSA 名字加 .s 后缀。
//   - 写缓存的算子返回更新后的缓存张量，读缓存的算子直接用这个值，依赖关系全部是显式 SSA。
//   - 路由专家支路用自然形状 [6, ...]（每个 token 发往 6 个专家）；manifest 按每个路由记一次。
//
// 切分标注（写在权重全局量上，就是求解器放置权重时的决策空间）：
//   - dsv4.split = {output = {dims, grain}, input = {dims, grain}}：只有列出的轴可以切。dims 是这个轴对应的张量维，
//     列了几维就按行优先合成一个轴；几维不相邻时（如 wo_a 的 [0, 2]）是分组矩阵，第一维是组号。
//     grain 是切片的最小单位：MX 量化块 32 个元素，int16 打包缩放的 64，其余 1。used 表示轴尾有填充，只用前 used 个。
//   - dsv4.copies = 384：路由专家的第 0 维是 384 个独立专家，每个专家按同一个轴各自切。
//   - dsv4.scope：routed、shared 只能放进对应的专家核池；没标的稠密权重可放进全部核、路由专家核或共享专家核；
//     host 留在主机内存，不切。
//   - dsv4.shard_with = @载荷：缩放张量跟载荷按同一方式切。
//   - dsv4.replicate_with = @主权重：小向量不单独切，在持有主权重切片的每个核上放一整份；
//     = "seq" 表示它被按序列执行的算子使用，每个核都放一整份。
//   - KV 缓存不是切分决策：每条序列的缓存按字节均摊到它那组核上，所以只标层级 dsv4.tier。
// 由 planner_py/examples/deepseek_mlir.py 生成；983 个 dsv4 算子已逐条与 manifest 核对。

!hc = tensor<4x5120xf32>                    // 层间 4 路 HC 状态
!hcm = tensor<4xf32>                        // HC 混合系数
!res = tensor<4x5120xbf16>                  // HC 残差（bf16）
!mixes = tensor<24xf32>                     // HC 的三组混合系数
!x = tensor<1x5120xbf16>                    // 归一化后的隐状态
!x8 = tensor<1x5120xf8E4M3FN>               // 同上，fp8 载荷
!x8s = tensor<1x160xf8E8M0FNU>              // 同上，每 32 个元素 1 个缩放
!rope = tensor<64xf32>                      // 一行 RoPE 角度
!win = tensor<1x128x1x528xi8>               // 滑窗 KV 缓存（128 行）
!cmp2 = tensor<1024x64x1x288xi8>            // 压缩 KV 缓存，ratio 2（L2、L8、L14）
!cmp1 = tensor<1024x128x1x288xi8>           // 压缩 KV 缓存，ratio 1（L20）
!idx2 = tensor<1024x64x1x64xi8>             // 索引键缓存，ratio 2
!idxs2 = tensor<1024x64x1x4xf8E8M0FNU>      // 索引键缓存的缩放，ratio 2
!idx1 = tensor<1024x128x1x64xi8>            // 索引键缓存，ratio 1
!idxs1 = tensor<1024x128x1x4xf8E8M0FNU>     // 索引键缓存的缩放，ratio 1
!state = tensor<1x8x1024xf32>               // C2A 压缩器的滚动状态

module @deepseek_v41_flash_decode attributes {dsv4.context = 131072 : i64} {
  // ---- input 的权重
  ml_program.global private @input.target_embedding_weight(#ml_program.extern : tensor<129280x5120xbf16>) : tensor<129280x5120xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @input.qkv_rope_tables(#ml_program.extern : tensor<2x131072x64xf32>) : tensor<2x131072x64xf32> {dsv4.split = {output = {dims = [0, 1], grain = 1}}}
  ml_program.global private @input.engram_token_map(#ml_program.extern : tensor<129280xi32>) : tensor<129280xi32> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @input.engram_multipliers(#ml_program.extern : tensor<2x4xi64>) : tensor<2x4xi64> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @input.engram_primes(#ml_program.extern : tensor<2x24xi32>) : tensor<2x24xi32> {dsv4.replicate_with = @input.engram_multipliers}
  ml_program.global private @input.engram_offsets(#ml_program.extern : tensor<2x24xi32>) : tensor<2x24xi32> {dsv4.replicate_with = @input.engram_multipliers}
  // ---- L0 的权重与缓存
  ml_program.global private @L0.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L0.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L0.hc_attn_fn}
  ml_program.global private @L0.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L0.hc_attn_fn}
  ml_program.global private @L0.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L0.hc_attn_fn}
  ml_program.global private @L0.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L0.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L0.wq_a}
  ml_program.global private @L0.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L0.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L0.wkv}
  ml_program.global private @L0.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L0.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L0.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L0.wq_b}
  ml_program.global private @L0.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L0.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L0.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L0.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L0.wo_a}
  ml_program.global private @L0.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L0.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L0.wo_b}
  ml_program.global private @L0.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L0.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L0.hc_ffn_fn}
  ml_program.global private @L0.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L0.hc_ffn_fn}
  ml_program.global private @L0.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L0.hc_ffn_fn}
  ml_program.global private @L0.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L0.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L0.gate_weight}
  ml_program.global private @L0.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L0.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L0.shared_w1}
  ml_program.global private @L0.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L0.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L0.shared_w3}
  ml_program.global private @L0.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L0.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L0.shared_w2}
  ml_program.global private @L0.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L0.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L0.routed_w1}
  ml_program.global private @L0.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L0.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L0.routed_w3}
  ml_program.global private @L0.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L0.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L0.routed_w2}
  ml_program.global private mutable @L0.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L1 的权重与缓存
  ml_program.global private @L1.engram_payload(#ml_program.extern : tensor<384006168x256xf8E4M3FN>) : tensor<384006168x256xf8E4M3FN> {dsv4.scope = "host"}
  ml_program.global private @L1.engram_scales(#ml_program.extern : tensor<384006168x8xf8E8M0FNU>) : tensor<384006168x8xf8E8M0FNU> {dsv4.shard_with = @L1.engram_payload}
  ml_program.global private @L1.engram_wkv(#ml_program.extern : tensor<6144x25792xf8E4M3FN>) : tensor<6144x25792xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1, used = 25600}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L1.engram_wkv_scale(#ml_program.extern : tensor<192x25792xf8E8M0FNU>) : tensor<192x25792xf8E8M0FNU> {dsv4.shard_with = @L1.engram_wkv}
  ml_program.global private @L1.engram_weight(#ml_program.extern : tensor<4x5120xf32>) : tensor<4x5120xf32> {dsv4.split = {output = {dims = [0, 1], grain = 1}}}
  ml_program.global private @L1.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L1.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L1.hc_attn_fn}
  ml_program.global private @L1.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L1.hc_attn_fn}
  ml_program.global private @L1.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L1.hc_attn_fn}
  ml_program.global private @L1.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L1.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L1.wq_a}
  ml_program.global private @L1.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L1.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L1.wkv}
  ml_program.global private @L1.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L1.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L1.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L1.wq_b}
  ml_program.global private @L1.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L1.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L1.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L1.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L1.wo_a}
  ml_program.global private @L1.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L1.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L1.wo_b}
  ml_program.global private @L1.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L1.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L1.hc_ffn_fn}
  ml_program.global private @L1.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L1.hc_ffn_fn}
  ml_program.global private @L1.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L1.hc_ffn_fn}
  ml_program.global private @L1.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L1.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L1.gate_weight}
  ml_program.global private @L1.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L1.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L1.shared_w1}
  ml_program.global private @L1.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L1.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L1.shared_w3}
  ml_program.global private @L1.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L1.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L1.shared_w2}
  ml_program.global private @L1.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L1.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L1.routed_w1}
  ml_program.global private @L1.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L1.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L1.routed_w3}
  ml_program.global private @L1.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L1.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L1.routed_w2}
  ml_program.global private mutable @L1.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L2 的权重与缓存
  ml_program.global private @L2.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L2.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L2.hc_attn_fn}
  ml_program.global private @L2.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L2.hc_attn_fn}
  ml_program.global private @L2.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L2.hc_attn_fn}
  ml_program.global private @L2.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L2.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L2.wq_a}
  ml_program.global private @L2.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L2.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L2.wkv}
  ml_program.global private @L2.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L2.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L2.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L2.wq_b}
  ml_program.global private @L2.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L2.index_wq_b(#ml_program.extern : tensor<1280x4096xf8E4M3FN>) : tensor<1280x4096xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L2.index_wq_b_scale(#ml_program.extern : tensor<40x4096xf8E8M0FNU>) : tensor<40x4096xf8E8M0FNU> {dsv4.shard_with = @L2.index_wq_b}
  ml_program.global private @L2.index_weights_proj(#ml_program.extern : tensor<5120x32xbf16>) : tensor<5120x32xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L2.compressor_wkv(#ml_program.extern : tensor<5120x512xbf16>) : tensor<5120x512xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L2.compressor_wgate(#ml_program.extern : tensor<5120x512xbf16>) : tensor<5120x512xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L2.compressor_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L2.index_wk(#ml_program.extern : tensor<512x128xbf16>) : tensor<512x128xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L2.index_norm_weight(#ml_program.extern : tensor<128xbf16>) : tensor<128xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L2.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L2.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L2.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L2.wo_a}
  ml_program.global private @L2.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L2.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L2.wo_b}
  ml_program.global private @L2.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L2.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L2.hc_ffn_fn}
  ml_program.global private @L2.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L2.hc_ffn_fn}
  ml_program.global private @L2.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L2.hc_ffn_fn}
  ml_program.global private @L2.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L2.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L2.gate_weight}
  ml_program.global private @L2.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L2.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L2.shared_w1}
  ml_program.global private @L2.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L2.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L2.shared_w3}
  ml_program.global private @L2.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L2.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L2.shared_w2}
  ml_program.global private @L2.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L2.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L2.routed_w1}
  ml_program.global private @L2.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L2.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L2.routed_w3}
  ml_program.global private @L2.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L2.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L2.routed_w2}
  ml_program.global private mutable @L2.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  ml_program.global private mutable @L2.compressed_cache(#ml_program.extern : tensor<1024x64x1x288xi8>) : tensor<1024x64x1x288xi8> {dsv4.tier = "history"}
  ml_program.global private mutable @L2.index_cache(#ml_program.extern : tensor<1024x64x1x64xi8>) : tensor<1024x64x1x64xi8> {dsv4.tier = "index"}
  ml_program.global private mutable @L2.index_cache_scale(#ml_program.extern : tensor<1024x64x1x4xf8E8M0FNU>) : tensor<1024x64x1x4xf8E8M0FNU> {dsv4.tier = "index"}
  ml_program.global private mutable @L2.state_cache(#ml_program.extern : tensor<1x8x1024xf32>) : tensor<1x8x1024xf32> {dsv4.tier = "state"}
  // ---- L3 的权重与缓存
  ml_program.global private @L3.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L3.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L3.hc_attn_fn}
  ml_program.global private @L3.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L3.hc_attn_fn}
  ml_program.global private @L3.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L3.hc_attn_fn}
  ml_program.global private @L3.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L3.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L3.wq_a}
  ml_program.global private @L3.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L3.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L3.wkv}
  ml_program.global private @L3.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L3.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L3.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L3.wq_b}
  ml_program.global private @L3.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L3.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L3.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L3.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L3.wo_a}
  ml_program.global private @L3.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L3.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L3.wo_b}
  ml_program.global private @L3.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L3.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L3.hc_ffn_fn}
  ml_program.global private @L3.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L3.hc_ffn_fn}
  ml_program.global private @L3.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L3.hc_ffn_fn}
  ml_program.global private @L3.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L3.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L3.gate_weight}
  ml_program.global private @L3.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L3.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L3.shared_w1}
  ml_program.global private @L3.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L3.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L3.shared_w3}
  ml_program.global private @L3.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L3.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L3.shared_w2}
  ml_program.global private @L3.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L3.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L3.routed_w1}
  ml_program.global private @L3.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L3.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L3.routed_w3}
  ml_program.global private @L3.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L3.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L3.routed_w2}
  ml_program.global private mutable @L3.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L4 的权重与缓存
  ml_program.global private @L4.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L4.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L4.hc_attn_fn}
  ml_program.global private @L4.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L4.hc_attn_fn}
  ml_program.global private @L4.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L4.hc_attn_fn}
  ml_program.global private @L4.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L4.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L4.wq_a}
  ml_program.global private @L4.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L4.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L4.wkv}
  ml_program.global private @L4.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L4.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L4.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L4.wq_b}
  ml_program.global private @L4.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L4.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L4.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L4.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L4.wo_a}
  ml_program.global private @L4.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L4.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L4.wo_b}
  ml_program.global private @L4.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L4.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L4.hc_ffn_fn}
  ml_program.global private @L4.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L4.hc_ffn_fn}
  ml_program.global private @L4.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L4.hc_ffn_fn}
  ml_program.global private @L4.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L4.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L4.gate_weight}
  ml_program.global private @L4.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L4.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L4.shared_w1}
  ml_program.global private @L4.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L4.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L4.shared_w3}
  ml_program.global private @L4.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L4.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L4.shared_w2}
  ml_program.global private @L4.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L4.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L4.routed_w1}
  ml_program.global private @L4.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L4.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L4.routed_w3}
  ml_program.global private @L4.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L4.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L4.routed_w2}
  ml_program.global private mutable @L4.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L5 的权重与缓存
  ml_program.global private @L5.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L5.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L5.hc_attn_fn}
  ml_program.global private @L5.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L5.hc_attn_fn}
  ml_program.global private @L5.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L5.hc_attn_fn}
  ml_program.global private @L5.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L5.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L5.wq_a}
  ml_program.global private @L5.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L5.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L5.wkv}
  ml_program.global private @L5.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L5.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L5.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L5.wq_b}
  ml_program.global private @L5.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L5.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L5.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L5.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L5.wo_a}
  ml_program.global private @L5.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L5.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L5.wo_b}
  ml_program.global private @L5.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L5.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L5.hc_ffn_fn}
  ml_program.global private @L5.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L5.hc_ffn_fn}
  ml_program.global private @L5.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L5.hc_ffn_fn}
  ml_program.global private @L5.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L5.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L5.gate_weight}
  ml_program.global private @L5.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L5.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L5.shared_w1}
  ml_program.global private @L5.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L5.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L5.shared_w3}
  ml_program.global private @L5.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L5.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L5.shared_w2}
  ml_program.global private @L5.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L5.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L5.routed_w1}
  ml_program.global private @L5.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L5.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L5.routed_w3}
  ml_program.global private @L5.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L5.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L5.routed_w2}
  ml_program.global private mutable @L5.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L6 的权重与缓存
  ml_program.global private @L6.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L6.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L6.hc_attn_fn}
  ml_program.global private @L6.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L6.hc_attn_fn}
  ml_program.global private @L6.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L6.hc_attn_fn}
  ml_program.global private @L6.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L6.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L6.wq_a}
  ml_program.global private @L6.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L6.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L6.wkv}
  ml_program.global private @L6.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L6.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L6.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L6.wq_b}
  ml_program.global private @L6.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L6.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L6.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L6.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L6.wo_a}
  ml_program.global private @L6.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L6.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L6.wo_b}
  ml_program.global private @L6.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L6.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L6.hc_ffn_fn}
  ml_program.global private @L6.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L6.hc_ffn_fn}
  ml_program.global private @L6.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L6.hc_ffn_fn}
  ml_program.global private @L6.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L6.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L6.gate_weight}
  ml_program.global private @L6.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L6.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L6.shared_w1}
  ml_program.global private @L6.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L6.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L6.shared_w3}
  ml_program.global private @L6.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L6.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L6.shared_w2}
  ml_program.global private @L6.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L6.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L6.routed_w1}
  ml_program.global private @L6.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L6.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L6.routed_w3}
  ml_program.global private @L6.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L6.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L6.routed_w2}
  ml_program.global private mutable @L6.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L7 的权重与缓存
  ml_program.global private @L7.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L7.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L7.hc_attn_fn}
  ml_program.global private @L7.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L7.hc_attn_fn}
  ml_program.global private @L7.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L7.hc_attn_fn}
  ml_program.global private @L7.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L7.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L7.wq_a}
  ml_program.global private @L7.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L7.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L7.wkv}
  ml_program.global private @L7.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L7.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L7.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L7.wq_b}
  ml_program.global private @L7.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L7.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L7.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L7.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L7.wo_a}
  ml_program.global private @L7.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L7.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L7.wo_b}
  ml_program.global private @L7.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L7.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L7.hc_ffn_fn}
  ml_program.global private @L7.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L7.hc_ffn_fn}
  ml_program.global private @L7.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L7.hc_ffn_fn}
  ml_program.global private @L7.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L7.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L7.gate_weight}
  ml_program.global private @L7.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L7.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L7.shared_w1}
  ml_program.global private @L7.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L7.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L7.shared_w3}
  ml_program.global private @L7.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L7.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L7.shared_w2}
  ml_program.global private @L7.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L7.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L7.routed_w1}
  ml_program.global private @L7.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L7.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L7.routed_w3}
  ml_program.global private @L7.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L7.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L7.routed_w2}
  ml_program.global private mutable @L7.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L8 的权重与缓存
  ml_program.global private @L8.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L8.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L8.hc_attn_fn}
  ml_program.global private @L8.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L8.hc_attn_fn}
  ml_program.global private @L8.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L8.hc_attn_fn}
  ml_program.global private @L8.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L8.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L8.wq_a}
  ml_program.global private @L8.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L8.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L8.wkv}
  ml_program.global private @L8.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L8.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L8.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L8.wq_b}
  ml_program.global private @L8.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L8.index_wq_b(#ml_program.extern : tensor<1280x4096xf8E4M3FN>) : tensor<1280x4096xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L8.index_wq_b_scale(#ml_program.extern : tensor<40x4096xf8E8M0FNU>) : tensor<40x4096xf8E8M0FNU> {dsv4.shard_with = @L8.index_wq_b}
  ml_program.global private @L8.index_weights_proj(#ml_program.extern : tensor<5120x32xbf16>) : tensor<5120x32xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L8.compressor_wkv(#ml_program.extern : tensor<5120x512xbf16>) : tensor<5120x512xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L8.compressor_wgate(#ml_program.extern : tensor<5120x512xbf16>) : tensor<5120x512xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L8.compressor_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L8.index_wk(#ml_program.extern : tensor<512x128xbf16>) : tensor<512x128xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L8.index_norm_weight(#ml_program.extern : tensor<128xbf16>) : tensor<128xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L8.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L8.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L8.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L8.wo_a}
  ml_program.global private @L8.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L8.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L8.wo_b}
  ml_program.global private @L8.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L8.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L8.hc_ffn_fn}
  ml_program.global private @L8.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L8.hc_ffn_fn}
  ml_program.global private @L8.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L8.hc_ffn_fn}
  ml_program.global private @L8.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L8.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L8.gate_weight}
  ml_program.global private @L8.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L8.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L8.shared_w1}
  ml_program.global private @L8.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L8.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L8.shared_w3}
  ml_program.global private @L8.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L8.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L8.shared_w2}
  ml_program.global private @L8.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L8.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L8.routed_w1}
  ml_program.global private @L8.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L8.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L8.routed_w3}
  ml_program.global private @L8.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L8.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L8.routed_w2}
  ml_program.global private mutable @L8.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  ml_program.global private mutable @L8.compressed_cache(#ml_program.extern : tensor<1024x64x1x288xi8>) : tensor<1024x64x1x288xi8> {dsv4.tier = "history"}
  ml_program.global private mutable @L8.index_cache(#ml_program.extern : tensor<1024x64x1x64xi8>) : tensor<1024x64x1x64xi8> {dsv4.tier = "index"}
  ml_program.global private mutable @L8.index_cache_scale(#ml_program.extern : tensor<1024x64x1x4xf8E8M0FNU>) : tensor<1024x64x1x4xf8E8M0FNU> {dsv4.tier = "index"}
  ml_program.global private mutable @L8.state_cache(#ml_program.extern : tensor<1x8x1024xf32>) : tensor<1x8x1024xf32> {dsv4.tier = "state"}
  // ---- L9 的权重与缓存
  ml_program.global private @L9.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L9.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L9.hc_attn_fn}
  ml_program.global private @L9.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L9.hc_attn_fn}
  ml_program.global private @L9.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L9.hc_attn_fn}
  ml_program.global private @L9.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L9.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L9.wq_a}
  ml_program.global private @L9.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L9.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L9.wkv}
  ml_program.global private @L9.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L9.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L9.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L9.wq_b}
  ml_program.global private @L9.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L9.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L9.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L9.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L9.wo_a}
  ml_program.global private @L9.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L9.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L9.wo_b}
  ml_program.global private @L9.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L9.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L9.hc_ffn_fn}
  ml_program.global private @L9.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L9.hc_ffn_fn}
  ml_program.global private @L9.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L9.hc_ffn_fn}
  ml_program.global private @L9.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L9.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L9.gate_weight}
  ml_program.global private @L9.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L9.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L9.shared_w1}
  ml_program.global private @L9.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L9.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L9.shared_w3}
  ml_program.global private @L9.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L9.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L9.shared_w2}
  ml_program.global private @L9.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L9.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L9.routed_w1}
  ml_program.global private @L9.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L9.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L9.routed_w3}
  ml_program.global private @L9.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L9.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L9.routed_w2}
  ml_program.global private mutable @L9.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L10 的权重与缓存
  ml_program.global private @L10.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L10.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L10.hc_attn_fn}
  ml_program.global private @L10.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L10.hc_attn_fn}
  ml_program.global private @L10.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L10.hc_attn_fn}
  ml_program.global private @L10.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L10.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L10.wq_a}
  ml_program.global private @L10.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L10.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L10.wkv}
  ml_program.global private @L10.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L10.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L10.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L10.wq_b}
  ml_program.global private @L10.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L10.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L10.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L10.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L10.wo_a}
  ml_program.global private @L10.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L10.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L10.wo_b}
  ml_program.global private @L10.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L10.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L10.hc_ffn_fn}
  ml_program.global private @L10.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L10.hc_ffn_fn}
  ml_program.global private @L10.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L10.hc_ffn_fn}
  ml_program.global private @L10.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L10.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L10.gate_weight}
  ml_program.global private @L10.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L10.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L10.shared_w1}
  ml_program.global private @L10.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L10.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L10.shared_w3}
  ml_program.global private @L10.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L10.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L10.shared_w2}
  ml_program.global private @L10.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L10.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L10.routed_w1}
  ml_program.global private @L10.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L10.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L10.routed_w3}
  ml_program.global private @L10.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L10.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L10.routed_w2}
  ml_program.global private mutable @L10.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L11 的权重与缓存
  ml_program.global private @L11.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L11.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L11.hc_attn_fn}
  ml_program.global private @L11.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L11.hc_attn_fn}
  ml_program.global private @L11.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L11.hc_attn_fn}
  ml_program.global private @L11.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L11.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L11.wq_a}
  ml_program.global private @L11.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L11.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L11.wkv}
  ml_program.global private @L11.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L11.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L11.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L11.wq_b}
  ml_program.global private @L11.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L11.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L11.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L11.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L11.wo_a}
  ml_program.global private @L11.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L11.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L11.wo_b}
  ml_program.global private @L11.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L11.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L11.hc_ffn_fn}
  ml_program.global private @L11.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L11.hc_ffn_fn}
  ml_program.global private @L11.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L11.hc_ffn_fn}
  ml_program.global private @L11.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L11.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L11.gate_weight}
  ml_program.global private @L11.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L11.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L11.shared_w1}
  ml_program.global private @L11.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L11.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L11.shared_w3}
  ml_program.global private @L11.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L11.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L11.shared_w2}
  ml_program.global private @L11.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L11.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L11.routed_w1}
  ml_program.global private @L11.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L11.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L11.routed_w3}
  ml_program.global private @L11.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L11.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L11.routed_w2}
  ml_program.global private mutable @L11.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L12 的权重与缓存
  ml_program.global private @L12.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L12.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L12.hc_attn_fn}
  ml_program.global private @L12.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L12.hc_attn_fn}
  ml_program.global private @L12.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L12.hc_attn_fn}
  ml_program.global private @L12.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L12.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L12.wq_a}
  ml_program.global private @L12.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L12.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L12.wkv}
  ml_program.global private @L12.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L12.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L12.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L12.wq_b}
  ml_program.global private @L12.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L12.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L12.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L12.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L12.wo_a}
  ml_program.global private @L12.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L12.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L12.wo_b}
  ml_program.global private @L12.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L12.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L12.hc_ffn_fn}
  ml_program.global private @L12.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L12.hc_ffn_fn}
  ml_program.global private @L12.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L12.hc_ffn_fn}
  ml_program.global private @L12.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L12.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L12.gate_weight}
  ml_program.global private @L12.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L12.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L12.shared_w1}
  ml_program.global private @L12.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L12.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L12.shared_w3}
  ml_program.global private @L12.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L12.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L12.shared_w2}
  ml_program.global private @L12.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L12.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L12.routed_w1}
  ml_program.global private @L12.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L12.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L12.routed_w3}
  ml_program.global private @L12.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L12.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L12.routed_w2}
  ml_program.global private mutable @L12.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L13 的权重与缓存
  ml_program.global private @L13.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L13.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L13.hc_attn_fn}
  ml_program.global private @L13.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L13.hc_attn_fn}
  ml_program.global private @L13.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L13.hc_attn_fn}
  ml_program.global private @L13.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L13.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L13.wq_a}
  ml_program.global private @L13.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L13.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L13.wkv}
  ml_program.global private @L13.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L13.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L13.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L13.wq_b}
  ml_program.global private @L13.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L13.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L13.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L13.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L13.wo_a}
  ml_program.global private @L13.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L13.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L13.wo_b}
  ml_program.global private @L13.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L13.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L13.hc_ffn_fn}
  ml_program.global private @L13.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L13.hc_ffn_fn}
  ml_program.global private @L13.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L13.hc_ffn_fn}
  ml_program.global private @L13.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L13.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L13.gate_weight}
  ml_program.global private @L13.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L13.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L13.shared_w1}
  ml_program.global private @L13.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L13.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L13.shared_w3}
  ml_program.global private @L13.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L13.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L13.shared_w2}
  ml_program.global private @L13.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L13.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L13.routed_w1}
  ml_program.global private @L13.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L13.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L13.routed_w3}
  ml_program.global private @L13.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L13.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L13.routed_w2}
  ml_program.global private mutable @L13.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L14 的权重与缓存
  ml_program.global private @L14.engram_payload(#ml_program.extern : tensor<384016682x256xf8E4M3FN>) : tensor<384016682x256xf8E4M3FN> {dsv4.scope = "host"}
  ml_program.global private @L14.engram_scales(#ml_program.extern : tensor<384016682x8xf8E8M0FNU>) : tensor<384016682x8xf8E8M0FNU> {dsv4.shard_with = @L14.engram_payload}
  ml_program.global private @L14.engram_wkv(#ml_program.extern : tensor<6144x25792xf8E4M3FN>) : tensor<6144x25792xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1, used = 25600}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L14.engram_wkv_scale(#ml_program.extern : tensor<192x25792xf8E8M0FNU>) : tensor<192x25792xf8E8M0FNU> {dsv4.shard_with = @L14.engram_wkv}
  ml_program.global private @L14.engram_weight(#ml_program.extern : tensor<4x5120xf32>) : tensor<4x5120xf32> {dsv4.split = {output = {dims = [0, 1], grain = 1}}}
  ml_program.global private @L14.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L14.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L14.hc_attn_fn}
  ml_program.global private @L14.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L14.hc_attn_fn}
  ml_program.global private @L14.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L14.hc_attn_fn}
  ml_program.global private @L14.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L14.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L14.wq_a}
  ml_program.global private @L14.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L14.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L14.wkv}
  ml_program.global private @L14.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L14.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L14.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L14.wq_b}
  ml_program.global private @L14.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L14.index_wq_b(#ml_program.extern : tensor<1280x4096xf8E4M3FN>) : tensor<1280x4096xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L14.index_wq_b_scale(#ml_program.extern : tensor<40x4096xf8E8M0FNU>) : tensor<40x4096xf8E8M0FNU> {dsv4.shard_with = @L14.index_wq_b}
  ml_program.global private @L14.index_weights_proj(#ml_program.extern : tensor<5120x32xbf16>) : tensor<5120x32xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L14.compressor_wkv(#ml_program.extern : tensor<5120x512xbf16>) : tensor<5120x512xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L14.compressor_wgate(#ml_program.extern : tensor<5120x512xbf16>) : tensor<5120x512xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L14.compressor_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L14.index_wk(#ml_program.extern : tensor<512x128xbf16>) : tensor<512x128xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L14.index_norm_weight(#ml_program.extern : tensor<128xbf16>) : tensor<128xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L14.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L14.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L14.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L14.wo_a}
  ml_program.global private @L14.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L14.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L14.wo_b}
  ml_program.global private @L14.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L14.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L14.hc_ffn_fn}
  ml_program.global private @L14.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L14.hc_ffn_fn}
  ml_program.global private @L14.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L14.hc_ffn_fn}
  ml_program.global private @L14.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L14.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L14.gate_weight}
  ml_program.global private @L14.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L14.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L14.shared_w1}
  ml_program.global private @L14.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L14.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L14.shared_w3}
  ml_program.global private @L14.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L14.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L14.shared_w2}
  ml_program.global private @L14.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L14.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L14.routed_w1}
  ml_program.global private @L14.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L14.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L14.routed_w3}
  ml_program.global private @L14.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L14.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L14.routed_w2}
  ml_program.global private mutable @L14.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  ml_program.global private mutable @L14.compressed_cache(#ml_program.extern : tensor<1024x64x1x288xi8>) : tensor<1024x64x1x288xi8> {dsv4.tier = "history"}
  ml_program.global private mutable @L14.index_cache(#ml_program.extern : tensor<1024x64x1x64xi8>) : tensor<1024x64x1x64xi8> {dsv4.tier = "index"}
  ml_program.global private mutable @L14.index_cache_scale(#ml_program.extern : tensor<1024x64x1x4xf8E8M0FNU>) : tensor<1024x64x1x4xf8E8M0FNU> {dsv4.tier = "index"}
  ml_program.global private mutable @L14.state_cache(#ml_program.extern : tensor<1x8x1024xf32>) : tensor<1x8x1024xf32> {dsv4.tier = "state"}
  // ---- L15 的权重与缓存
  ml_program.global private @L15.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L15.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L15.hc_attn_fn}
  ml_program.global private @L15.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L15.hc_attn_fn}
  ml_program.global private @L15.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L15.hc_attn_fn}
  ml_program.global private @L15.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L15.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L15.wq_a}
  ml_program.global private @L15.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L15.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L15.wkv}
  ml_program.global private @L15.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L15.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L15.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L15.wq_b}
  ml_program.global private @L15.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L15.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L15.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L15.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L15.wo_a}
  ml_program.global private @L15.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L15.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L15.wo_b}
  ml_program.global private @L15.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L15.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L15.hc_ffn_fn}
  ml_program.global private @L15.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L15.hc_ffn_fn}
  ml_program.global private @L15.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L15.hc_ffn_fn}
  ml_program.global private @L15.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L15.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L15.gate_weight}
  ml_program.global private @L15.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L15.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L15.shared_w1}
  ml_program.global private @L15.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L15.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L15.shared_w3}
  ml_program.global private @L15.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L15.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L15.shared_w2}
  ml_program.global private @L15.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L15.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L15.routed_w1}
  ml_program.global private @L15.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L15.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L15.routed_w3}
  ml_program.global private @L15.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L15.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L15.routed_w2}
  ml_program.global private mutable @L15.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L16 的权重与缓存
  ml_program.global private @L16.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L16.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L16.hc_attn_fn}
  ml_program.global private @L16.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L16.hc_attn_fn}
  ml_program.global private @L16.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L16.hc_attn_fn}
  ml_program.global private @L16.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L16.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L16.wq_a}
  ml_program.global private @L16.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L16.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L16.wkv}
  ml_program.global private @L16.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L16.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L16.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L16.wq_b}
  ml_program.global private @L16.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L16.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L16.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L16.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L16.wo_a}
  ml_program.global private @L16.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L16.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L16.wo_b}
  ml_program.global private @L16.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L16.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L16.hc_ffn_fn}
  ml_program.global private @L16.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L16.hc_ffn_fn}
  ml_program.global private @L16.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L16.hc_ffn_fn}
  ml_program.global private @L16.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L16.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L16.gate_weight}
  ml_program.global private @L16.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L16.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L16.shared_w1}
  ml_program.global private @L16.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L16.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L16.shared_w3}
  ml_program.global private @L16.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L16.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L16.shared_w2}
  ml_program.global private @L16.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L16.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L16.routed_w1}
  ml_program.global private @L16.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L16.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L16.routed_w3}
  ml_program.global private @L16.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L16.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L16.routed_w2}
  ml_program.global private mutable @L16.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L17 的权重与缓存
  ml_program.global private @L17.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L17.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L17.hc_attn_fn}
  ml_program.global private @L17.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L17.hc_attn_fn}
  ml_program.global private @L17.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L17.hc_attn_fn}
  ml_program.global private @L17.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L17.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L17.wq_a}
  ml_program.global private @L17.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L17.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L17.wkv}
  ml_program.global private @L17.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L17.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L17.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L17.wq_b}
  ml_program.global private @L17.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L17.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L17.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L17.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L17.wo_a}
  ml_program.global private @L17.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L17.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L17.wo_b}
  ml_program.global private @L17.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L17.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L17.hc_ffn_fn}
  ml_program.global private @L17.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L17.hc_ffn_fn}
  ml_program.global private @L17.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L17.hc_ffn_fn}
  ml_program.global private @L17.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L17.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L17.gate_weight}
  ml_program.global private @L17.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L17.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L17.shared_w1}
  ml_program.global private @L17.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L17.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L17.shared_w3}
  ml_program.global private @L17.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L17.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L17.shared_w2}
  ml_program.global private @L17.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L17.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L17.routed_w1}
  ml_program.global private @L17.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L17.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L17.routed_w3}
  ml_program.global private @L17.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L17.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L17.routed_w2}
  ml_program.global private mutable @L17.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L18 的权重与缓存
  ml_program.global private @L18.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L18.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L18.hc_attn_fn}
  ml_program.global private @L18.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L18.hc_attn_fn}
  ml_program.global private @L18.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L18.hc_attn_fn}
  ml_program.global private @L18.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L18.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L18.wq_a}
  ml_program.global private @L18.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L18.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L18.wkv}
  ml_program.global private @L18.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L18.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L18.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L18.wq_b}
  ml_program.global private @L18.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L18.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L18.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L18.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L18.wo_a}
  ml_program.global private @L18.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L18.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L18.wo_b}
  ml_program.global private @L18.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L18.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L18.hc_ffn_fn}
  ml_program.global private @L18.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L18.hc_ffn_fn}
  ml_program.global private @L18.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L18.hc_ffn_fn}
  ml_program.global private @L18.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L18.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L18.gate_weight}
  ml_program.global private @L18.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L18.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L18.shared_w1}
  ml_program.global private @L18.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L18.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L18.shared_w3}
  ml_program.global private @L18.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L18.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L18.shared_w2}
  ml_program.global private @L18.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L18.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L18.routed_w1}
  ml_program.global private @L18.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L18.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L18.routed_w3}
  ml_program.global private @L18.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L18.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L18.routed_w2}
  ml_program.global private mutable @L18.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L19 的权重与缓存
  ml_program.global private @L19.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L19.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L19.hc_attn_fn}
  ml_program.global private @L19.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L19.hc_attn_fn}
  ml_program.global private @L19.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L19.hc_attn_fn}
  ml_program.global private @L19.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L19.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L19.wq_a}
  ml_program.global private @L19.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L19.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L19.wkv}
  ml_program.global private @L19.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L19.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L19.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L19.wq_b}
  ml_program.global private @L19.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L19.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L19.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L19.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L19.wo_a}
  ml_program.global private @L19.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L19.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L19.wo_b}
  ml_program.global private @L19.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L19.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L19.hc_ffn_fn}
  ml_program.global private @L19.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L19.hc_ffn_fn}
  ml_program.global private @L19.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L19.hc_ffn_fn}
  ml_program.global private @L19.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L19.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L19.gate_weight}
  ml_program.global private @L19.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L19.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L19.shared_w1}
  ml_program.global private @L19.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L19.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L19.shared_w3}
  ml_program.global private @L19.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L19.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L19.shared_w2}
  ml_program.global private @L19.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L19.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L19.routed_w1}
  ml_program.global private @L19.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L19.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L19.routed_w3}
  ml_program.global private @L19.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L19.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L19.routed_w2}
  ml_program.global private mutable @L19.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L20 的权重与缓存
  ml_program.global private @L20.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L20.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L20.hc_attn_fn}
  ml_program.global private @L20.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L20.hc_attn_fn}
  ml_program.global private @L20.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L20.hc_attn_fn}
  ml_program.global private @L20.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L20.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L20.wq_a}
  ml_program.global private @L20.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L20.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L20.wkv}
  ml_program.global private @L20.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L20.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L20.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L20.wq_b}
  ml_program.global private @L20.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L20.index_wq_b(#ml_program.extern : tensor<1280x4096xf8E4M3FN>) : tensor<1280x4096xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L20.index_wq_b_scale(#ml_program.extern : tensor<40x4096xf8E8M0FNU>) : tensor<40x4096xf8E8M0FNU> {dsv4.shard_with = @L20.index_wq_b}
  ml_program.global private @L20.index_weights_proj(#ml_program.extern : tensor<5120x32xbf16>) : tensor<5120x32xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L20.c1a_compressor_wkv(#ml_program.extern : tensor<5120x512xbf16>) : tensor<5120x512xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L20.compressor_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L20.index_wk(#ml_program.extern : tensor<512x128xbf16>) : tensor<512x128xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L20.index_norm_weight(#ml_program.extern : tensor<128xbf16>) : tensor<128xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L20.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L20.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L20.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L20.wo_a}
  ml_program.global private @L20.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L20.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L20.wo_b}
  ml_program.global private @L20.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L20.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L20.hc_ffn_fn}
  ml_program.global private @L20.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L20.hc_ffn_fn}
  ml_program.global private @L20.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L20.hc_ffn_fn}
  ml_program.global private @L20.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L20.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L20.gate_weight}
  ml_program.global private @L20.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L20.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L20.shared_w1}
  ml_program.global private @L20.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L20.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L20.shared_w3}
  ml_program.global private @L20.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L20.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L20.shared_w2}
  ml_program.global private @L20.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L20.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L20.routed_w1}
  ml_program.global private @L20.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L20.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L20.routed_w3}
  ml_program.global private @L20.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L20.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L20.routed_w2}
  ml_program.global private mutable @L20.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  ml_program.global private mutable @L20.compressed_cache(#ml_program.extern : tensor<1024x128x1x288xi8>) : tensor<1024x128x1x288xi8> {dsv4.tier = "history"}
  ml_program.global private mutable @L20.index_cache(#ml_program.extern : tensor<1024x128x1x64xi8>) : tensor<1024x128x1x64xi8> {dsv4.tier = "index"}
  ml_program.global private mutable @L20.index_cache_scale(#ml_program.extern : tensor<1024x128x1x4xf8E8M0FNU>) : tensor<1024x128x1x4xf8E8M0FNU> {dsv4.tier = "index"}
  // ---- L21 的权重与缓存
  ml_program.global private @L21.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L21.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L21.hc_attn_fn}
  ml_program.global private @L21.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L21.hc_attn_fn}
  ml_program.global private @L21.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L21.hc_attn_fn}
  ml_program.global private @L21.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L21.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L21.wq_a}
  ml_program.global private @L21.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L21.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L21.wkv}
  ml_program.global private @L21.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L21.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L21.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L21.wq_b}
  ml_program.global private @L21.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L21.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L21.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L21.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L21.wo_a}
  ml_program.global private @L21.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L21.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L21.wo_b}
  ml_program.global private @L21.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L21.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L21.hc_ffn_fn}
  ml_program.global private @L21.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L21.hc_ffn_fn}
  ml_program.global private @L21.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L21.hc_ffn_fn}
  ml_program.global private @L21.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L21.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L21.gate_weight}
  ml_program.global private @L21.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L21.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L21.shared_w1}
  ml_program.global private @L21.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L21.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L21.shared_w3}
  ml_program.global private @L21.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L21.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L21.shared_w2}
  ml_program.global private @L21.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L21.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L21.routed_w1}
  ml_program.global private @L21.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L21.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L21.routed_w3}
  ml_program.global private @L21.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L21.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L21.routed_w2}
  ml_program.global private mutable @L21.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L22 的权重与缓存
  ml_program.global private @L22.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L22.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L22.hc_attn_fn}
  ml_program.global private @L22.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L22.hc_attn_fn}
  ml_program.global private @L22.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L22.hc_attn_fn}
  ml_program.global private @L22.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L22.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L22.wq_a}
  ml_program.global private @L22.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L22.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L22.wkv}
  ml_program.global private @L22.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L22.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L22.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L22.wq_b}
  ml_program.global private @L22.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L22.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L22.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L22.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L22.wo_a}
  ml_program.global private @L22.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L22.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L22.wo_b}
  ml_program.global private @L22.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L22.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L22.hc_ffn_fn}
  ml_program.global private @L22.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L22.hc_ffn_fn}
  ml_program.global private @L22.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L22.hc_ffn_fn}
  ml_program.global private @L22.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L22.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L22.gate_weight}
  ml_program.global private @L22.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L22.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L22.shared_w1}
  ml_program.global private @L22.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L22.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L22.shared_w3}
  ml_program.global private @L22.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L22.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L22.shared_w2}
  ml_program.global private @L22.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L22.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L22.routed_w1}
  ml_program.global private @L22.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L22.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L22.routed_w3}
  ml_program.global private @L22.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L22.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L22.routed_w2}
  ml_program.global private mutable @L22.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L23 的权重与缓存
  ml_program.global private @L23.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L23.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L23.hc_attn_fn}
  ml_program.global private @L23.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L23.hc_attn_fn}
  ml_program.global private @L23.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L23.hc_attn_fn}
  ml_program.global private @L23.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L23.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L23.wq_a}
  ml_program.global private @L23.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L23.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L23.wkv}
  ml_program.global private @L23.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L23.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L23.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L23.wq_b}
  ml_program.global private @L23.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L23.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L23.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L23.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L23.wo_a}
  ml_program.global private @L23.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L23.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L23.wo_b}
  ml_program.global private @L23.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L23.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L23.hc_ffn_fn}
  ml_program.global private @L23.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L23.hc_ffn_fn}
  ml_program.global private @L23.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L23.hc_ffn_fn}
  ml_program.global private @L23.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L23.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L23.gate_weight}
  ml_program.global private @L23.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L23.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L23.shared_w1}
  ml_program.global private @L23.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L23.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L23.shared_w3}
  ml_program.global private @L23.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L23.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L23.shared_w2}
  ml_program.global private @L23.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L23.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L23.routed_w1}
  ml_program.global private @L23.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L23.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L23.routed_w3}
  ml_program.global private @L23.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L23.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L23.routed_w2}
  ml_program.global private mutable @L23.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L24 的权重与缓存
  ml_program.global private @L24.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L24.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L24.hc_attn_fn}
  ml_program.global private @L24.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L24.hc_attn_fn}
  ml_program.global private @L24.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L24.hc_attn_fn}
  ml_program.global private @L24.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L24.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L24.wq_a}
  ml_program.global private @L24.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L24.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L24.wkv}
  ml_program.global private @L24.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L24.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L24.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L24.wq_b}
  ml_program.global private @L24.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L24.index_wq_b(#ml_program.extern : tensor<1280x4096xf8E4M3FN>) : tensor<1280x4096xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L24.index_wq_b_scale(#ml_program.extern : tensor<40x4096xf8E8M0FNU>) : tensor<40x4096xf8E8M0FNU> {dsv4.shard_with = @L24.index_wq_b}
  ml_program.global private @L24.index_weights_proj(#ml_program.extern : tensor<5120x32xbf16>) : tensor<5120x32xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L24.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L24.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L24.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L24.wo_a}
  ml_program.global private @L24.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L24.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L24.wo_b}
  ml_program.global private @L24.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L24.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L24.hc_ffn_fn}
  ml_program.global private @L24.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L24.hc_ffn_fn}
  ml_program.global private @L24.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L24.hc_ffn_fn}
  ml_program.global private @L24.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L24.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L24.gate_weight}
  ml_program.global private @L24.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L24.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L24.shared_w1}
  ml_program.global private @L24.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L24.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L24.shared_w3}
  ml_program.global private @L24.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L24.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L24.shared_w2}
  ml_program.global private @L24.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L24.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L24.routed_w1}
  ml_program.global private @L24.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L24.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L24.routed_w3}
  ml_program.global private @L24.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L24.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L24.routed_w2}
  ml_program.global private mutable @L24.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L25 的权重与缓存
  ml_program.global private @L25.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L25.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L25.hc_attn_fn}
  ml_program.global private @L25.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L25.hc_attn_fn}
  ml_program.global private @L25.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L25.hc_attn_fn}
  ml_program.global private @L25.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L25.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L25.wq_a}
  ml_program.global private @L25.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L25.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L25.wkv}
  ml_program.global private @L25.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L25.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L25.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L25.wq_b}
  ml_program.global private @L25.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L25.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L25.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L25.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L25.wo_a}
  ml_program.global private @L25.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L25.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L25.wo_b}
  ml_program.global private @L25.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L25.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L25.hc_ffn_fn}
  ml_program.global private @L25.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L25.hc_ffn_fn}
  ml_program.global private @L25.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L25.hc_ffn_fn}
  ml_program.global private @L25.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L25.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L25.gate_weight}
  ml_program.global private @L25.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L25.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L25.shared_w1}
  ml_program.global private @L25.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L25.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L25.shared_w3}
  ml_program.global private @L25.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L25.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L25.shared_w2}
  ml_program.global private @L25.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L25.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L25.routed_w1}
  ml_program.global private @L25.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L25.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L25.routed_w3}
  ml_program.global private @L25.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L25.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L25.routed_w2}
  ml_program.global private mutable @L25.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L26 的权重与缓存
  ml_program.global private @L26.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L26.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L26.hc_attn_fn}
  ml_program.global private @L26.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L26.hc_attn_fn}
  ml_program.global private @L26.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L26.hc_attn_fn}
  ml_program.global private @L26.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L26.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L26.wq_a}
  ml_program.global private @L26.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L26.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L26.wkv}
  ml_program.global private @L26.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L26.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L26.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L26.wq_b}
  ml_program.global private @L26.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L26.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L26.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L26.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L26.wo_a}
  ml_program.global private @L26.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L26.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L26.wo_b}
  ml_program.global private @L26.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L26.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L26.hc_ffn_fn}
  ml_program.global private @L26.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L26.hc_ffn_fn}
  ml_program.global private @L26.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L26.hc_ffn_fn}
  ml_program.global private @L26.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L26.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L26.gate_weight}
  ml_program.global private @L26.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L26.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L26.shared_w1}
  ml_program.global private @L26.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L26.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L26.shared_w3}
  ml_program.global private @L26.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L26.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L26.shared_w2}
  ml_program.global private @L26.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L26.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L26.routed_w1}
  ml_program.global private @L26.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L26.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L26.routed_w3}
  ml_program.global private @L26.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L26.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L26.routed_w2}
  ml_program.global private mutable @L26.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L27 的权重与缓存
  ml_program.global private @L27.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L27.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L27.hc_attn_fn}
  ml_program.global private @L27.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L27.hc_attn_fn}
  ml_program.global private @L27.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L27.hc_attn_fn}
  ml_program.global private @L27.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L27.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L27.wq_a}
  ml_program.global private @L27.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L27.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L27.wkv}
  ml_program.global private @L27.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L27.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L27.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L27.wq_b}
  ml_program.global private @L27.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L27.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L27.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L27.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L27.wo_a}
  ml_program.global private @L27.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L27.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L27.wo_b}
  ml_program.global private @L27.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L27.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L27.hc_ffn_fn}
  ml_program.global private @L27.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L27.hc_ffn_fn}
  ml_program.global private @L27.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L27.hc_ffn_fn}
  ml_program.global private @L27.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L27.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L27.gate_weight}
  ml_program.global private @L27.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L27.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L27.shared_w1}
  ml_program.global private @L27.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L27.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L27.shared_w3}
  ml_program.global private @L27.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L27.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L27.shared_w2}
  ml_program.global private @L27.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L27.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L27.routed_w1}
  ml_program.global private @L27.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L27.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L27.routed_w3}
  ml_program.global private @L27.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L27.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L27.routed_w2}
  ml_program.global private mutable @L27.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L28 的权重与缓存
  ml_program.global private @L28.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L28.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L28.hc_attn_fn}
  ml_program.global private @L28.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L28.hc_attn_fn}
  ml_program.global private @L28.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L28.hc_attn_fn}
  ml_program.global private @L28.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L28.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L28.wq_a}
  ml_program.global private @L28.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L28.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L28.wkv}
  ml_program.global private @L28.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L28.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L28.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L28.wq_b}
  ml_program.global private @L28.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L28.index_wq_b(#ml_program.extern : tensor<1280x4096xf8E4M3FN>) : tensor<1280x4096xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L28.index_wq_b_scale(#ml_program.extern : tensor<40x4096xf8E8M0FNU>) : tensor<40x4096xf8E8M0FNU> {dsv4.shard_with = @L28.index_wq_b}
  ml_program.global private @L28.index_weights_proj(#ml_program.extern : tensor<5120x32xbf16>) : tensor<5120x32xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L28.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L28.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L28.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L28.wo_a}
  ml_program.global private @L28.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L28.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L28.wo_b}
  ml_program.global private @L28.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L28.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L28.hc_ffn_fn}
  ml_program.global private @L28.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L28.hc_ffn_fn}
  ml_program.global private @L28.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L28.hc_ffn_fn}
  ml_program.global private @L28.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L28.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L28.gate_weight}
  ml_program.global private @L28.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L28.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L28.shared_w1}
  ml_program.global private @L28.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L28.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L28.shared_w3}
  ml_program.global private @L28.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L28.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L28.shared_w2}
  ml_program.global private @L28.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L28.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L28.routed_w1}
  ml_program.global private @L28.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L28.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L28.routed_w3}
  ml_program.global private @L28.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L28.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L28.routed_w2}
  ml_program.global private mutable @L28.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L29 的权重与缓存
  ml_program.global private @L29.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L29.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L29.hc_attn_fn}
  ml_program.global private @L29.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L29.hc_attn_fn}
  ml_program.global private @L29.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L29.hc_attn_fn}
  ml_program.global private @L29.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L29.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L29.wq_a}
  ml_program.global private @L29.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L29.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L29.wkv}
  ml_program.global private @L29.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L29.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L29.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L29.wq_b}
  ml_program.global private @L29.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L29.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L29.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L29.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L29.wo_a}
  ml_program.global private @L29.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L29.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L29.wo_b}
  ml_program.global private @L29.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L29.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L29.hc_ffn_fn}
  ml_program.global private @L29.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L29.hc_ffn_fn}
  ml_program.global private @L29.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L29.hc_ffn_fn}
  ml_program.global private @L29.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L29.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L29.gate_weight}
  ml_program.global private @L29.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L29.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L29.shared_w1}
  ml_program.global private @L29.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L29.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L29.shared_w3}
  ml_program.global private @L29.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L29.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L29.shared_w2}
  ml_program.global private @L29.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L29.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L29.routed_w1}
  ml_program.global private @L29.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L29.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L29.routed_w3}
  ml_program.global private @L29.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L29.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L29.routed_w2}
  ml_program.global private mutable @L29.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L30 的权重与缓存
  ml_program.global private @L30.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L30.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L30.hc_attn_fn}
  ml_program.global private @L30.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L30.hc_attn_fn}
  ml_program.global private @L30.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L30.hc_attn_fn}
  ml_program.global private @L30.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L30.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L30.wq_a}
  ml_program.global private @L30.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L30.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L30.wkv}
  ml_program.global private @L30.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L30.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L30.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L30.wq_b}
  ml_program.global private @L30.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L30.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L30.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L30.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L30.wo_a}
  ml_program.global private @L30.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L30.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L30.wo_b}
  ml_program.global private @L30.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L30.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L30.hc_ffn_fn}
  ml_program.global private @L30.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L30.hc_ffn_fn}
  ml_program.global private @L30.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L30.hc_ffn_fn}
  ml_program.global private @L30.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L30.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L30.gate_weight}
  ml_program.global private @L30.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L30.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L30.shared_w1}
  ml_program.global private @L30.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L30.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L30.shared_w3}
  ml_program.global private @L30.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L30.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L30.shared_w2}
  ml_program.global private @L30.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L30.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L30.routed_w1}
  ml_program.global private @L30.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L30.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L30.routed_w3}
  ml_program.global private @L30.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L30.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L30.routed_w2}
  ml_program.global private mutable @L30.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L31 的权重与缓存
  ml_program.global private @L31.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L31.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L31.hc_attn_fn}
  ml_program.global private @L31.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L31.hc_attn_fn}
  ml_program.global private @L31.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L31.hc_attn_fn}
  ml_program.global private @L31.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L31.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L31.wq_a}
  ml_program.global private @L31.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L31.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L31.wkv}
  ml_program.global private @L31.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L31.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L31.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L31.wq_b}
  ml_program.global private @L31.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L31.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L31.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L31.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L31.wo_a}
  ml_program.global private @L31.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L31.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L31.wo_b}
  ml_program.global private @L31.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L31.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L31.hc_ffn_fn}
  ml_program.global private @L31.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L31.hc_ffn_fn}
  ml_program.global private @L31.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L31.hc_ffn_fn}
  ml_program.global private @L31.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L31.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L31.gate_weight}
  ml_program.global private @L31.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L31.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L31.shared_w1}
  ml_program.global private @L31.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L31.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L31.shared_w3}
  ml_program.global private @L31.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L31.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L31.shared_w2}
  ml_program.global private @L31.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L31.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L31.routed_w1}
  ml_program.global private @L31.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L31.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L31.routed_w3}
  ml_program.global private @L31.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L31.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L31.routed_w2}
  ml_program.global private mutable @L31.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L32 的权重与缓存
  ml_program.global private @L32.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L32.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L32.hc_attn_fn}
  ml_program.global private @L32.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L32.hc_attn_fn}
  ml_program.global private @L32.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L32.hc_attn_fn}
  ml_program.global private @L32.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L32.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L32.wq_a}
  ml_program.global private @L32.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L32.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L32.wkv}
  ml_program.global private @L32.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L32.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L32.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L32.wq_b}
  ml_program.global private @L32.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L32.index_wq_b(#ml_program.extern : tensor<1280x4096xf8E4M3FN>) : tensor<1280x4096xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L32.index_wq_b_scale(#ml_program.extern : tensor<40x4096xf8E8M0FNU>) : tensor<40x4096xf8E8M0FNU> {dsv4.shard_with = @L32.index_wq_b}
  ml_program.global private @L32.index_weights_proj(#ml_program.extern : tensor<5120x32xbf16>) : tensor<5120x32xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L32.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L32.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L32.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L32.wo_a}
  ml_program.global private @L32.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L32.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L32.wo_b}
  ml_program.global private @L32.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L32.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L32.hc_ffn_fn}
  ml_program.global private @L32.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L32.hc_ffn_fn}
  ml_program.global private @L32.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L32.hc_ffn_fn}
  ml_program.global private @L32.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L32.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L32.gate_weight}
  ml_program.global private @L32.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L32.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L32.shared_w1}
  ml_program.global private @L32.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L32.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L32.shared_w3}
  ml_program.global private @L32.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L32.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L32.shared_w2}
  ml_program.global private @L32.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L32.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L32.routed_w1}
  ml_program.global private @L32.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L32.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L32.routed_w3}
  ml_program.global private @L32.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L32.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L32.routed_w2}
  ml_program.global private mutable @L32.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L33 的权重与缓存
  ml_program.global private @L33.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L33.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L33.hc_attn_fn}
  ml_program.global private @L33.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L33.hc_attn_fn}
  ml_program.global private @L33.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L33.hc_attn_fn}
  ml_program.global private @L33.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L33.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L33.wq_a}
  ml_program.global private @L33.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L33.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L33.wkv}
  ml_program.global private @L33.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L33.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L33.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L33.wq_b}
  ml_program.global private @L33.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L33.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L33.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L33.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L33.wo_a}
  ml_program.global private @L33.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L33.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L33.wo_b}
  ml_program.global private @L33.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L33.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L33.hc_ffn_fn}
  ml_program.global private @L33.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L33.hc_ffn_fn}
  ml_program.global private @L33.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L33.hc_ffn_fn}
  ml_program.global private @L33.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L33.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L33.gate_weight}
  ml_program.global private @L33.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L33.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L33.shared_w1}
  ml_program.global private @L33.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L33.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L33.shared_w3}
  ml_program.global private @L33.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L33.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L33.shared_w2}
  ml_program.global private @L33.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L33.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L33.routed_w1}
  ml_program.global private @L33.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L33.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L33.routed_w3}
  ml_program.global private @L33.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L33.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L33.routed_w2}
  ml_program.global private mutable @L33.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L34 的权重与缓存
  ml_program.global private @L34.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L34.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L34.hc_attn_fn}
  ml_program.global private @L34.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L34.hc_attn_fn}
  ml_program.global private @L34.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L34.hc_attn_fn}
  ml_program.global private @L34.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L34.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L34.wq_a}
  ml_program.global private @L34.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L34.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L34.wkv}
  ml_program.global private @L34.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L34.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L34.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L34.wq_b}
  ml_program.global private @L34.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L34.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L34.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L34.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L34.wo_a}
  ml_program.global private @L34.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L34.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L34.wo_b}
  ml_program.global private @L34.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L34.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L34.hc_ffn_fn}
  ml_program.global private @L34.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L34.hc_ffn_fn}
  ml_program.global private @L34.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L34.hc_ffn_fn}
  ml_program.global private @L34.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L34.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L34.gate_weight}
  ml_program.global private @L34.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L34.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L34.shared_w1}
  ml_program.global private @L34.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L34.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L34.shared_w3}
  ml_program.global private @L34.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L34.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L34.shared_w2}
  ml_program.global private @L34.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L34.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L34.routed_w1}
  ml_program.global private @L34.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L34.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L34.routed_w3}
  ml_program.global private @L34.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L34.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L34.routed_w2}
  ml_program.global private mutable @L34.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L35 的权重与缓存
  ml_program.global private @L35.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L35.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L35.hc_attn_fn}
  ml_program.global private @L35.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L35.hc_attn_fn}
  ml_program.global private @L35.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L35.hc_attn_fn}
  ml_program.global private @L35.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L35.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L35.wq_a}
  ml_program.global private @L35.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L35.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L35.wkv}
  ml_program.global private @L35.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L35.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L35.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L35.wq_b}
  ml_program.global private @L35.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L35.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L35.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L35.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L35.wo_a}
  ml_program.global private @L35.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L35.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L35.wo_b}
  ml_program.global private @L35.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L35.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L35.hc_ffn_fn}
  ml_program.global private @L35.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L35.hc_ffn_fn}
  ml_program.global private @L35.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L35.hc_ffn_fn}
  ml_program.global private @L35.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L35.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L35.gate_weight}
  ml_program.global private @L35.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L35.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L35.shared_w1}
  ml_program.global private @L35.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L35.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L35.shared_w3}
  ml_program.global private @L35.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L35.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L35.shared_w2}
  ml_program.global private @L35.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L35.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L35.routed_w1}
  ml_program.global private @L35.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L35.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L35.routed_w3}
  ml_program.global private @L35.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L35.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L35.routed_w2}
  ml_program.global private mutable @L35.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L36 的权重与缓存
  ml_program.global private @L36.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L36.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L36.hc_attn_fn}
  ml_program.global private @L36.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L36.hc_attn_fn}
  ml_program.global private @L36.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L36.hc_attn_fn}
  ml_program.global private @L36.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L36.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L36.wq_a}
  ml_program.global private @L36.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L36.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L36.wkv}
  ml_program.global private @L36.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L36.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L36.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L36.wq_b}
  ml_program.global private @L36.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L36.index_wq_b(#ml_program.extern : tensor<1280x4096xf8E4M3FN>) : tensor<1280x4096xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L36.index_wq_b_scale(#ml_program.extern : tensor<40x4096xf8E8M0FNU>) : tensor<40x4096xf8E8M0FNU> {dsv4.shard_with = @L36.index_wq_b}
  ml_program.global private @L36.index_weights_proj(#ml_program.extern : tensor<5120x32xbf16>) : tensor<5120x32xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L36.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L36.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L36.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L36.wo_a}
  ml_program.global private @L36.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L36.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L36.wo_b}
  ml_program.global private @L36.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L36.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L36.hc_ffn_fn}
  ml_program.global private @L36.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L36.hc_ffn_fn}
  ml_program.global private @L36.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L36.hc_ffn_fn}
  ml_program.global private @L36.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L36.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L36.gate_weight}
  ml_program.global private @L36.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L36.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L36.shared_w1}
  ml_program.global private @L36.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L36.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L36.shared_w3}
  ml_program.global private @L36.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L36.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L36.shared_w2}
  ml_program.global private @L36.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L36.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L36.routed_w1}
  ml_program.global private @L36.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L36.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L36.routed_w3}
  ml_program.global private @L36.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L36.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L36.routed_w2}
  ml_program.global private mutable @L36.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L37 的权重与缓存
  ml_program.global private @L37.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L37.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L37.hc_attn_fn}
  ml_program.global private @L37.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L37.hc_attn_fn}
  ml_program.global private @L37.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L37.hc_attn_fn}
  ml_program.global private @L37.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L37.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L37.wq_a}
  ml_program.global private @L37.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L37.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L37.wkv}
  ml_program.global private @L37.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L37.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L37.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L37.wq_b}
  ml_program.global private @L37.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L37.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L37.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L37.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L37.wo_a}
  ml_program.global private @L37.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L37.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L37.wo_b}
  ml_program.global private @L37.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L37.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L37.hc_ffn_fn}
  ml_program.global private @L37.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L37.hc_ffn_fn}
  ml_program.global private @L37.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L37.hc_ffn_fn}
  ml_program.global private @L37.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L37.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L37.gate_weight}
  ml_program.global private @L37.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L37.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L37.shared_w1}
  ml_program.global private @L37.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L37.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L37.shared_w3}
  ml_program.global private @L37.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L37.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L37.shared_w2}
  ml_program.global private @L37.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L37.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L37.routed_w1}
  ml_program.global private @L37.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L37.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L37.routed_w3}
  ml_program.global private @L37.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L37.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L37.routed_w2}
  ml_program.global private mutable @L37.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L38 的权重与缓存
  ml_program.global private @L38.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L38.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L38.hc_attn_fn}
  ml_program.global private @L38.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L38.hc_attn_fn}
  ml_program.global private @L38.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L38.hc_attn_fn}
  ml_program.global private @L38.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L38.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L38.wq_a}
  ml_program.global private @L38.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L38.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L38.wkv}
  ml_program.global private @L38.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L38.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L38.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L38.wq_b}
  ml_program.global private @L38.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L38.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L38.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L38.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L38.wo_a}
  ml_program.global private @L38.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L38.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L38.wo_b}
  ml_program.global private @L38.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L38.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L38.hc_ffn_fn}
  ml_program.global private @L38.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L38.hc_ffn_fn}
  ml_program.global private @L38.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L38.hc_ffn_fn}
  ml_program.global private @L38.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L38.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L38.gate_weight}
  ml_program.global private @L38.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L38.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L38.shared_w1}
  ml_program.global private @L38.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L38.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L38.shared_w3}
  ml_program.global private @L38.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L38.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L38.shared_w2}
  ml_program.global private @L38.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L38.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L38.routed_w1}
  ml_program.global private @L38.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L38.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L38.routed_w3}
  ml_program.global private @L38.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L38.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L38.routed_w2}
  ml_program.global private mutable @L38.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- L39 的权重与缓存
  ml_program.global private @L39.hc_attn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L39.hc_attn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L39.hc_attn_fn}
  ml_program.global private @L39.hc_attn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L39.hc_attn_fn}
  ml_program.global private @L39.attn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L39.hc_attn_fn}
  ml_program.global private @L39.wq_a(#ml_program.extern : tensor<5120x1280xf8E4M3FN>) : tensor<5120x1280xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L39.wq_a_scale(#ml_program.extern : tensor<160x1280xf8E8M0FNU>) : tensor<160x1280xf8E8M0FNU> {dsv4.shard_with = @L39.wq_a}
  ml_program.global private @L39.wkv(#ml_program.extern : tensor<5120x512xf8E4M3FN>) : tensor<5120x512xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L39.wkv_scale(#ml_program.extern : tensor<160x512xf8E8M0FNU>) : tensor<160x512xf8E8M0FNU> {dsv4.shard_with = @L39.wkv}
  ml_program.global private @L39.q_norm_weight(#ml_program.extern : tensor<1280xbf16>) : tensor<1280xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @L39.wq_b(#ml_program.extern : tensor<1280x32768xf8E4M3FN>) : tensor<1280x32768xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L39.wq_b_scale(#ml_program.extern : tensor<40x32768xf8E8M0FNU>) : tensor<40x32768xf8E8M0FNU> {dsv4.shard_with = @L39.wq_b}
  ml_program.global private @L39.kv_norm_weight(#ml_program.extern : tensor<512xbf16>) : tensor<512xbf16> {dsv4.replicate_with = "seq"}
  ml_program.global private @L39.attn_sink(#ml_program.extern : tensor<64xf32>) : tensor<64xf32> {dsv4.scope = "seq", dsv4.replicate_with = "seq"}
  ml_program.global private @L39.wo_a(#ml_program.extern : tensor<8x4096x1024xf8E4M3FN>) : tensor<8x4096x1024xf8E4M3FN> {dsv4.split = {output = {dims = [0, 2], grain = 1}, input = {dims = [1], grain = 64}}}
  ml_program.global private @L39.wo_a_scale(#ml_program.extern : tensor<8x64x1024xi16>) : tensor<8x64x1024xi16> {dsv4.shard_with = @L39.wo_a}
  ml_program.global private @L39.wo_b(#ml_program.extern : tensor<8192x5120xf8E4M3FN>) : tensor<8192x5120xf8E4M3FN> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 64}}}
  ml_program.global private @L39.wo_b_scale(#ml_program.extern : tensor<128x5120xi16>) : tensor<128x5120xi16> {dsv4.shard_with = @L39.wo_b}
  ml_program.global private @L39.hc_ffn_fn(#ml_program.extern : tensor<20480x24xf32>) : tensor<20480x24xf32> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L39.hc_ffn_scale(#ml_program.extern : tensor<3xf32>) : tensor<3xf32> {dsv4.replicate_with = @L39.hc_ffn_fn}
  ml_program.global private @L39.hc_ffn_base(#ml_program.extern : tensor<24xf32>) : tensor<24xf32> {dsv4.replicate_with = @L39.hc_ffn_fn}
  ml_program.global private @L39.ffn_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.replicate_with = @L39.hc_ffn_fn}
  ml_program.global private @L39.gate_weight(#ml_program.extern : tensor<5120x384xbf16>) : tensor<5120x384xbf16> {dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 1}}}
  ml_program.global private @L39.correction_bias(#ml_program.extern : tensor<384xf32>) : tensor<384xf32> {dsv4.replicate_with = @L39.gate_weight}
  ml_program.global private @L39.shared_w1(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L39.shared_w1_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L39.shared_w1}
  ml_program.global private @L39.shared_w3(#ml_program.extern : tensor<5120x2304xf8E4M3FN>) : tensor<5120x2304xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L39.shared_w3_scale(#ml_program.extern : tensor<160x2304xf8E8M0FNU>) : tensor<160x2304xf8E8M0FNU> {dsv4.shard_with = @L39.shared_w3}
  ml_program.global private @L39.shared_w2(#ml_program.extern : tensor<2304x5120xf8E4M3FN>) : tensor<2304x5120xf8E4M3FN> {dsv4.scope = "shared", dsv4.split = {output = {dims = [1], grain = 1}, input = {dims = [0], grain = 32}}}
  ml_program.global private @L39.shared_w2_scale(#ml_program.extern : tensor<72x5120xf8E8M0FNU>) : tensor<72x5120xf8E8M0FNU> {dsv4.shard_with = @L39.shared_w2}
  ml_program.global private @L39.routed_w1(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L39.routed_w1_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L39.routed_w1}
  ml_program.global private @L39.routed_w3(#ml_program.extern : tensor<384x5120x2304xf4E2M1FN>) : tensor<384x5120x2304xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L39.routed_w3_scale(#ml_program.extern : tensor<384x160x2304xf8E8M0FNU>) : tensor<384x160x2304xf8E8M0FNU> {dsv4.shard_with = @L39.routed_w3}
  ml_program.global private @L39.routed_w2(#ml_program.extern : tensor<384x2304x5120xf4E2M1FN>) : tensor<384x2304x5120xf4E2M1FN> {dsv4.scope = "routed", dsv4.copies = 384, dsv4.split = {output = {dims = [2], grain = 1}, input = {dims = [1], grain = 32}}}
  ml_program.global private @L39.routed_w2_scale(#ml_program.extern : tensor<384x72x5120xf8E8M0FNU>) : tensor<384x72x5120xf8E8M0FNU> {dsv4.shard_with = @L39.routed_w2}
  ml_program.global private mutable @L39.window_cache(#ml_program.extern : tensor<1x128x1x528xi8>) : tensor<1x128x1x528xi8> {dsv4.tier = "window"}
  // ---- output 的权重
  ml_program.global private @output.final_norm_weight(#ml_program.extern : tensor<5120xbf16>) : tensor<5120xbf16> {dsv4.split = {output = {dims = [0], grain = 1}}}
  ml_program.global private @output.lm_head(#ml_program.extern : tensor<5120x129280xbf16>) : tensor<5120x129280xbf16> {dsv4.split = {output = {dims = [1], grain = 1}}}

  func.func private @input(%token: tensor<1xi64>, %position: tensor<1xi32>, %history: tensor<4xi32>) -> (!hc, !hcm, !rope, !rope, !rope, tensor<24xi32>, tensor<24xi32>) {
    %target_embedding_weight = ml_program.global_load_const @input.target_embedding_weight : tensor<129280x5120xbf16>
    %qkv_rope_tables = ml_program.global_load_const @input.qkv_rope_tables : tensor<2x131072x64xf32>
    %engram_token_map = ml_program.global_load_const @input.engram_token_map : tensor<129280xi32>
    %engram_multipliers = ml_program.global_load_const @input.engram_multipliers : tensor<2x4xi64>
    %engram_primes = ml_program.global_load_const @input.engram_primes : tensor<2x24xi32>
    %engram_offsets = ml_program.global_load_const @input.engram_offsets : tensor<2x24xi32>
    %h0, %m0 = "dsv4.embed_hc"(%token, %target_embedding_weight) : (tensor<1xi64>, tensor<129280x5120xbf16>) -> (!hc, !hcm)
    %rope_base, %rope_cmp, %rope_pair = "dsv4.rope_rows"(%position, %qkv_rope_tables) : (tensor<1xi32>, tensor<2x131072x64xf32>) -> (!rope, !rope, !rope)
    %ngram = "dsv4.token_map"(%history, %engram_token_map) : (tensor<4xi32>, tensor<129280xi32>) -> tensor<4xi32>
    %hash_l1, %hash_l14 = "dsv4.ngram_hash"(%ngram, %engram_multipliers, %engram_primes, %engram_offsets) : (tensor<4xi32>, tensor<2x4xi64>, tensor<2x24xi32>, tensor<2x24xi32>) -> (tensor<24xi32>, tensor<24xi32>)
    return %h0, %m0, %rope_base, %rope_cmp, %rope_pair, %hash_l1, %hash_l14 : !hc, !hcm, !rope, !rope, !rope, tensor<24xi32>, tensor<24xi32>
  }

  func.func private @layer_0(%h: !hc, %m: !hcm, %rope_base: !rope) -> (!hc, !hcm) attributes {dsv4.mode = "swa", dsv4.ratio = 0} {
    %hc_attn_fn = ml_program.global_load_const @L0.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L0.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L0.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L0.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L0.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L0.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L0.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L0.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L0.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L0.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L0.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L0.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L0.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L0.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L0.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L0.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L0.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L0.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L0.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L0.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L0.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L0.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L0.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L0.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L0.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L0.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L0.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L0.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L0.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L0.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L0.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L0.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L0.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L0.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L0.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L0.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_base, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_base, %wc.1, %attn_sink) {scope = "seq", window = 128, selected = 0} : (tensor<1x32768xbf16>, !rope, !win, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L0.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_1(%h: !hc, %m: !hcm, %rope_base: !rope, %hash_l1: tensor<24xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "swa", dsv4.ratio = 0, dsv4.engram = "true"} {
    %engram_payload = ml_program.global_load_const @L1.engram_payload : tensor<384006168x256xf8E4M3FN>
    %engram_payload.s = ml_program.global_load_const @L1.engram_scales : tensor<384006168x8xf8E8M0FNU>
    %engram_wkv = ml_program.global_load_const @L1.engram_wkv : tensor<6144x25792xf8E4M3FN>
    %engram_wkv.s = ml_program.global_load_const @L1.engram_wkv_scale : tensor<192x25792xf8E8M0FNU>
    %engram_weight = ml_program.global_load_const @L1.engram_weight : tensor<4x5120xf32>
    %hc_attn_fn = ml_program.global_load_const @L1.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L1.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L1.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L1.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L1.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L1.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L1.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L1.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L1.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L1.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L1.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L1.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L1.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L1.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L1.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L1.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L1.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L1.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L1.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L1.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L1.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L1.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L1.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L1.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L1.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L1.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L1.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L1.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L1.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L1.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L1.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L1.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L1.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L1.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L1.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L1.window_cache : !win
    %eg, %eg.s = "dsv4.host_gather"(%hash_l1, %engram_payload, %engram_payload.s) {scope = "host"} : (tensor<24xi32>, tensor<384006168x256xf8E4M3FN>, tensor<384006168x8xf8E8M0FNU>) -> (tensor<1x6144xf8E4M3FN>, tensor<1x192xf8E8M0FNU>)
    %egp = "dsv4.matmul"(%eg, %eg.s, %engram_wkv, %engram_wkv.s) {used_cols = 25600} : (tensor<1x6144xf8E4M3FN>, tensor<1x192xf8E8M0FNU>, tensor<6144x25792xf8E4M3FN>, tensor<192x25792xf8E8M0FNU>) -> tensor<1x25600xbf16>
    %hg, %mg = "dsv4.engram_gate"(%h, %m, %egp, %engram_weight) : (!hc, !hcm, tensor<1x25600xbf16>, tensor<4x5120xf32>) -> (!hc, !hcm)
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%hg, %mg, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_base, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_base, %wc.1, %attn_sink) {scope = "seq", window = 128, selected = 0} : (tensor<1x32768xbf16>, !rope, !win, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L1.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_2(%h: !hc, %m: !hcm, %rope_cmp: !rope, %rope_pair: !rope) -> (!hc, !hcm, !cmp2, tensor<512xi32>) attributes {dsv4.mode = "full", dsv4.ratio = 2, dsv4.kv_source = "L2", dsv4.index_source = "L2"} {
    %hc_attn_fn = ml_program.global_load_const @L2.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L2.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L2.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L2.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L2.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L2.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L2.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L2.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L2.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L2.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L2.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L2.kv_norm_weight : tensor<512xbf16>
    %index_wq_b = ml_program.global_load_const @L2.index_wq_b : tensor<1280x4096xf8E4M3FN>
    %index_wq_b.s = ml_program.global_load_const @L2.index_wq_b_scale : tensor<40x4096xf8E8M0FNU>
    %index_weights_proj = ml_program.global_load_const @L2.index_weights_proj : tensor<5120x32xbf16>
    %compressor_wkv = ml_program.global_load_const @L2.compressor_wkv : tensor<5120x512xbf16>
    %compressor_wgate = ml_program.global_load_const @L2.compressor_wgate : tensor<5120x512xbf16>
    %compressor_norm_weight = ml_program.global_load_const @L2.compressor_norm_weight : tensor<512xbf16>
    %index_wk = ml_program.global_load_const @L2.index_wk : tensor<512x128xbf16>
    %index_norm_weight = ml_program.global_load_const @L2.index_norm_weight : tensor<128xbf16>
    %attn_sink = ml_program.global_load_const @L2.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L2.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L2.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L2.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L2.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L2.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L2.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L2.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L2.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L2.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L2.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L2.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L2.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L2.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L2.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L2.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L2.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L2.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L2.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L2.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L2.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L2.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L2.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L2.window_cache : !win
    %cc = ml_program.global_load @L2.compressed_cache : !cmp2
    %ic = ml_program.global_load @L2.index_cache : !idx2
    %ics = ml_program.global_load @L2.index_cache_scale : !idxs2
    %sc = ml_program.global_load @L2.state_cache : !state
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %iq = "dsv4.matmul"(%qn, %qn.s, %index_wq_b, %index_wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x4096xf8E4M3FN>, tensor<40x4096xf8E8M0FNU>) -> tensor<1x4096xbf16>
    %iqp, %iqp.s = "dsv4.rope_quant"(%iq, %rope_cmp) : (tensor<1x4096xbf16>, !rope) -> (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>)
    %iw = "dsv4.matmul"(%xn_a, %index_weights_proj) : (!x, tensor<5120x32xbf16>) -> tensor<1x32xbf16>
    %ckv = "dsv4.matmul"(%xn_a, %compressor_wkv) : (!x, tensor<5120x512xbf16>) -> tensor<1x512xf32>
    %cg = "dsv4.matmul"(%xn_a, %compressor_wgate) : (!x, tensor<5120x512xbf16>) -> tensor<1x512xf32>
    %ck, %cc.1, %sc.1 = "dsv4.compress_write"(%ckv, %cg, %rope_pair, %cc, %sc, %compressor_norm_weight) {scope = "seq", ratio = 2} : (tensor<1x512xf32>, tensor<1x512xf32>, !rope, !cmp2, !state, tensor<512xbf16>) -> (tensor<1x512xbf16>, !cmp2, !state)
    %ik = "dsv4.matmul"(%ck, %index_wk) : (tensor<1x512xbf16>, tensor<512x128xbf16>) -> tensor<1x128xbf16>
    %ic.1, %ics.1 = "dsv4.index_write"(%ik, %rope_pair, %ic, %ics, %index_norm_weight) {scope = "seq"} : (tensor<1x128xbf16>, !rope, !idx2, !idxs2, tensor<128xbf16>) -> (!idx2, !idxs2)
    %sel = "dsv4.index_topk"(%iqp, %iqp.s, %iw, %ic.1, %ics.1) {scope = "seq", k = 512, rows = 65536} : (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>, tensor<1x32xbf16>, !idx2, !idxs2) -> tensor<512xi32>
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %sel, %wc.1, %cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L2.window_cache = %wc.1 : !win
    ml_program.global_store @L2.compressed_cache = %cc.1 : !cmp2
    ml_program.global_store @L2.index_cache = %ic.1 : !idx2
    ml_program.global_store @L2.index_cache_scale = %ics.1 : !idxs2
    ml_program.global_store @L2.state_cache = %sc.1 : !state
    return %h_out, %m_out, %cc.1, %sel : !hc, !hcm, !cmp2, tensor<512xi32>
  }

  func.func private @layer_3(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L2.cc.1: !cmp2, %L2.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 2, dsv4.kv_source = "L2", dsv4.index_source = "L2"} {
    %hc_attn_fn = ml_program.global_load_const @L3.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L3.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L3.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L3.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L3.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L3.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L3.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L3.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L3.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L3.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L3.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L3.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L3.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L3.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L3.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L3.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L3.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L3.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L3.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L3.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L3.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L3.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L3.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L3.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L3.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L3.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L3.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L3.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L3.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L3.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L3.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L3.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L3.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L3.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L3.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L3.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L2.sel, %wc.1, %L2.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L3.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_4(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L2.cc.1: !cmp2, %L2.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 2, dsv4.kv_source = "L2", dsv4.index_source = "L2"} {
    %hc_attn_fn = ml_program.global_load_const @L4.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L4.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L4.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L4.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L4.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L4.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L4.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L4.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L4.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L4.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L4.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L4.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L4.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L4.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L4.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L4.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L4.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L4.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L4.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L4.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L4.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L4.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L4.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L4.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L4.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L4.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L4.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L4.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L4.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L4.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L4.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L4.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L4.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L4.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L4.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L4.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L2.sel, %wc.1, %L2.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L4.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_5(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L2.cc.1: !cmp2, %L2.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 2, dsv4.kv_source = "L2", dsv4.index_source = "L2"} {
    %hc_attn_fn = ml_program.global_load_const @L5.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L5.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L5.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L5.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L5.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L5.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L5.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L5.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L5.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L5.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L5.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L5.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L5.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L5.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L5.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L5.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L5.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L5.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L5.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L5.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L5.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L5.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L5.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L5.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L5.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L5.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L5.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L5.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L5.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L5.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L5.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L5.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L5.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L5.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L5.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L5.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L2.sel, %wc.1, %L2.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L5.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_6(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L2.cc.1: !cmp2, %L2.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 2, dsv4.kv_source = "L2", dsv4.index_source = "L2"} {
    %hc_attn_fn = ml_program.global_load_const @L6.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L6.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L6.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L6.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L6.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L6.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L6.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L6.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L6.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L6.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L6.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L6.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L6.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L6.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L6.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L6.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L6.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L6.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L6.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L6.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L6.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L6.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L6.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L6.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L6.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L6.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L6.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L6.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L6.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L6.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L6.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L6.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L6.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L6.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L6.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L6.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L2.sel, %wc.1, %L2.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L6.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_7(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L2.cc.1: !cmp2, %L2.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 2, dsv4.kv_source = "L2", dsv4.index_source = "L2"} {
    %hc_attn_fn = ml_program.global_load_const @L7.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L7.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L7.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L7.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L7.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L7.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L7.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L7.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L7.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L7.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L7.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L7.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L7.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L7.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L7.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L7.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L7.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L7.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L7.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L7.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L7.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L7.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L7.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L7.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L7.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L7.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L7.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L7.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L7.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L7.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L7.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L7.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L7.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L7.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L7.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L7.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L2.sel, %wc.1, %L2.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L7.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_8(%h: !hc, %m: !hcm, %rope_cmp: !rope, %rope_pair: !rope) -> (!hc, !hcm, !cmp2, tensor<512xi32>) attributes {dsv4.mode = "full", dsv4.ratio = 2, dsv4.kv_source = "L8", dsv4.index_source = "L8"} {
    %hc_attn_fn = ml_program.global_load_const @L8.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L8.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L8.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L8.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L8.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L8.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L8.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L8.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L8.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L8.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L8.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L8.kv_norm_weight : tensor<512xbf16>
    %index_wq_b = ml_program.global_load_const @L8.index_wq_b : tensor<1280x4096xf8E4M3FN>
    %index_wq_b.s = ml_program.global_load_const @L8.index_wq_b_scale : tensor<40x4096xf8E8M0FNU>
    %index_weights_proj = ml_program.global_load_const @L8.index_weights_proj : tensor<5120x32xbf16>
    %compressor_wkv = ml_program.global_load_const @L8.compressor_wkv : tensor<5120x512xbf16>
    %compressor_wgate = ml_program.global_load_const @L8.compressor_wgate : tensor<5120x512xbf16>
    %compressor_norm_weight = ml_program.global_load_const @L8.compressor_norm_weight : tensor<512xbf16>
    %index_wk = ml_program.global_load_const @L8.index_wk : tensor<512x128xbf16>
    %index_norm_weight = ml_program.global_load_const @L8.index_norm_weight : tensor<128xbf16>
    %attn_sink = ml_program.global_load_const @L8.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L8.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L8.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L8.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L8.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L8.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L8.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L8.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L8.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L8.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L8.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L8.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L8.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L8.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L8.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L8.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L8.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L8.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L8.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L8.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L8.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L8.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L8.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L8.window_cache : !win
    %cc = ml_program.global_load @L8.compressed_cache : !cmp2
    %ic = ml_program.global_load @L8.index_cache : !idx2
    %ics = ml_program.global_load @L8.index_cache_scale : !idxs2
    %sc = ml_program.global_load @L8.state_cache : !state
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %iq = "dsv4.matmul"(%qn, %qn.s, %index_wq_b, %index_wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x4096xf8E4M3FN>, tensor<40x4096xf8E8M0FNU>) -> tensor<1x4096xbf16>
    %iqp, %iqp.s = "dsv4.rope_quant"(%iq, %rope_cmp) : (tensor<1x4096xbf16>, !rope) -> (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>)
    %iw = "dsv4.matmul"(%xn_a, %index_weights_proj) : (!x, tensor<5120x32xbf16>) -> tensor<1x32xbf16>
    %ckv = "dsv4.matmul"(%xn_a, %compressor_wkv) : (!x, tensor<5120x512xbf16>) -> tensor<1x512xf32>
    %cg = "dsv4.matmul"(%xn_a, %compressor_wgate) : (!x, tensor<5120x512xbf16>) -> tensor<1x512xf32>
    %ck, %cc.1, %sc.1 = "dsv4.compress_write"(%ckv, %cg, %rope_pair, %cc, %sc, %compressor_norm_weight) {scope = "seq", ratio = 2} : (tensor<1x512xf32>, tensor<1x512xf32>, !rope, !cmp2, !state, tensor<512xbf16>) -> (tensor<1x512xbf16>, !cmp2, !state)
    %ik = "dsv4.matmul"(%ck, %index_wk) : (tensor<1x512xbf16>, tensor<512x128xbf16>) -> tensor<1x128xbf16>
    %ic.1, %ics.1 = "dsv4.index_write"(%ik, %rope_pair, %ic, %ics, %index_norm_weight) {scope = "seq"} : (tensor<1x128xbf16>, !rope, !idx2, !idxs2, tensor<128xbf16>) -> (!idx2, !idxs2)
    %sel = "dsv4.index_topk"(%iqp, %iqp.s, %iw, %ic.1, %ics.1) {scope = "seq", k = 512, rows = 65536} : (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>, tensor<1x32xbf16>, !idx2, !idxs2) -> tensor<512xi32>
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %sel, %wc.1, %cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L8.window_cache = %wc.1 : !win
    ml_program.global_store @L8.compressed_cache = %cc.1 : !cmp2
    ml_program.global_store @L8.index_cache = %ic.1 : !idx2
    ml_program.global_store @L8.index_cache_scale = %ics.1 : !idxs2
    ml_program.global_store @L8.state_cache = %sc.1 : !state
    return %h_out, %m_out, %cc.1, %sel : !hc, !hcm, !cmp2, tensor<512xi32>
  }

  func.func private @layer_9(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L8.cc.1: !cmp2, %L8.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 2, dsv4.kv_source = "L8", dsv4.index_source = "L8"} {
    %hc_attn_fn = ml_program.global_load_const @L9.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L9.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L9.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L9.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L9.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L9.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L9.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L9.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L9.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L9.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L9.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L9.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L9.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L9.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L9.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L9.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L9.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L9.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L9.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L9.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L9.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L9.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L9.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L9.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L9.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L9.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L9.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L9.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L9.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L9.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L9.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L9.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L9.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L9.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L9.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L9.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L8.sel, %wc.1, %L8.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L9.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_10(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L8.cc.1: !cmp2, %L8.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 2, dsv4.kv_source = "L8", dsv4.index_source = "L8"} {
    %hc_attn_fn = ml_program.global_load_const @L10.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L10.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L10.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L10.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L10.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L10.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L10.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L10.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L10.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L10.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L10.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L10.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L10.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L10.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L10.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L10.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L10.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L10.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L10.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L10.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L10.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L10.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L10.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L10.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L10.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L10.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L10.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L10.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L10.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L10.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L10.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L10.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L10.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L10.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L10.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L10.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L8.sel, %wc.1, %L8.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L10.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_11(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L8.cc.1: !cmp2, %L8.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 2, dsv4.kv_source = "L8", dsv4.index_source = "L8"} {
    %hc_attn_fn = ml_program.global_load_const @L11.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L11.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L11.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L11.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L11.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L11.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L11.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L11.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L11.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L11.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L11.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L11.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L11.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L11.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L11.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L11.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L11.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L11.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L11.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L11.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L11.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L11.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L11.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L11.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L11.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L11.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L11.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L11.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L11.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L11.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L11.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L11.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L11.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L11.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L11.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L11.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L8.sel, %wc.1, %L8.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L11.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_12(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L8.cc.1: !cmp2, %L8.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 2, dsv4.kv_source = "L8", dsv4.index_source = "L8"} {
    %hc_attn_fn = ml_program.global_load_const @L12.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L12.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L12.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L12.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L12.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L12.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L12.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L12.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L12.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L12.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L12.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L12.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L12.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L12.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L12.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L12.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L12.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L12.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L12.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L12.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L12.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L12.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L12.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L12.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L12.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L12.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L12.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L12.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L12.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L12.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L12.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L12.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L12.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L12.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L12.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L12.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L8.sel, %wc.1, %L8.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L12.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_13(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L8.cc.1: !cmp2, %L8.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 2, dsv4.kv_source = "L8", dsv4.index_source = "L8"} {
    %hc_attn_fn = ml_program.global_load_const @L13.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L13.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L13.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L13.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L13.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L13.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L13.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L13.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L13.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L13.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L13.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L13.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L13.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L13.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L13.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L13.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L13.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L13.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L13.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L13.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L13.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L13.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L13.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L13.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L13.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L13.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L13.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L13.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L13.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L13.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L13.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L13.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L13.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L13.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L13.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L13.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L8.sel, %wc.1, %L8.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L13.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_14(%h: !hc, %m: !hcm, %rope_cmp: !rope, %rope_pair: !rope, %hash_l14: tensor<24xi32>) -> (!hc, !hcm, !cmp2, tensor<512xi32>) attributes {dsv4.mode = "full", dsv4.ratio = 2, dsv4.kv_source = "L14", dsv4.index_source = "L14", dsv4.engram = "true"} {
    %engram_payload = ml_program.global_load_const @L14.engram_payload : tensor<384016682x256xf8E4M3FN>
    %engram_payload.s = ml_program.global_load_const @L14.engram_scales : tensor<384016682x8xf8E8M0FNU>
    %engram_wkv = ml_program.global_load_const @L14.engram_wkv : tensor<6144x25792xf8E4M3FN>
    %engram_wkv.s = ml_program.global_load_const @L14.engram_wkv_scale : tensor<192x25792xf8E8M0FNU>
    %engram_weight = ml_program.global_load_const @L14.engram_weight : tensor<4x5120xf32>
    %hc_attn_fn = ml_program.global_load_const @L14.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L14.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L14.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L14.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L14.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L14.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L14.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L14.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L14.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L14.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L14.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L14.kv_norm_weight : tensor<512xbf16>
    %index_wq_b = ml_program.global_load_const @L14.index_wq_b : tensor<1280x4096xf8E4M3FN>
    %index_wq_b.s = ml_program.global_load_const @L14.index_wq_b_scale : tensor<40x4096xf8E8M0FNU>
    %index_weights_proj = ml_program.global_load_const @L14.index_weights_proj : tensor<5120x32xbf16>
    %compressor_wkv = ml_program.global_load_const @L14.compressor_wkv : tensor<5120x512xbf16>
    %compressor_wgate = ml_program.global_load_const @L14.compressor_wgate : tensor<5120x512xbf16>
    %compressor_norm_weight = ml_program.global_load_const @L14.compressor_norm_weight : tensor<512xbf16>
    %index_wk = ml_program.global_load_const @L14.index_wk : tensor<512x128xbf16>
    %index_norm_weight = ml_program.global_load_const @L14.index_norm_weight : tensor<128xbf16>
    %attn_sink = ml_program.global_load_const @L14.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L14.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L14.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L14.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L14.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L14.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L14.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L14.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L14.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L14.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L14.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L14.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L14.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L14.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L14.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L14.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L14.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L14.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L14.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L14.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L14.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L14.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L14.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L14.window_cache : !win
    %cc = ml_program.global_load @L14.compressed_cache : !cmp2
    %ic = ml_program.global_load @L14.index_cache : !idx2
    %ics = ml_program.global_load @L14.index_cache_scale : !idxs2
    %sc = ml_program.global_load @L14.state_cache : !state
    %eg, %eg.s = "dsv4.host_gather"(%hash_l14, %engram_payload, %engram_payload.s) {scope = "host"} : (tensor<24xi32>, tensor<384016682x256xf8E4M3FN>, tensor<384016682x8xf8E8M0FNU>) -> (tensor<1x6144xf8E4M3FN>, tensor<1x192xf8E8M0FNU>)
    %egp = "dsv4.matmul"(%eg, %eg.s, %engram_wkv, %engram_wkv.s) {used_cols = 25600} : (tensor<1x6144xf8E4M3FN>, tensor<1x192xf8E8M0FNU>, tensor<6144x25792xf8E4M3FN>, tensor<192x25792xf8E8M0FNU>) -> tensor<1x25600xbf16>
    %hg, %mg = "dsv4.engram_gate"(%h, %m, %egp, %engram_weight) : (!hc, !hcm, tensor<1x25600xbf16>, tensor<4x5120xf32>) -> (!hc, !hcm)
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%hg, %mg, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %iq = "dsv4.matmul"(%qn, %qn.s, %index_wq_b, %index_wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x4096xf8E4M3FN>, tensor<40x4096xf8E8M0FNU>) -> tensor<1x4096xbf16>
    %iqp, %iqp.s = "dsv4.rope_quant"(%iq, %rope_cmp) : (tensor<1x4096xbf16>, !rope) -> (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>)
    %iw = "dsv4.matmul"(%xn_a, %index_weights_proj) : (!x, tensor<5120x32xbf16>) -> tensor<1x32xbf16>
    %ckv = "dsv4.matmul"(%xn_a, %compressor_wkv) : (!x, tensor<5120x512xbf16>) -> tensor<1x512xf32>
    %cg = "dsv4.matmul"(%xn_a, %compressor_wgate) : (!x, tensor<5120x512xbf16>) -> tensor<1x512xf32>
    %ck, %cc.1, %sc.1 = "dsv4.compress_write"(%ckv, %cg, %rope_pair, %cc, %sc, %compressor_norm_weight) {scope = "seq", ratio = 2} : (tensor<1x512xf32>, tensor<1x512xf32>, !rope, !cmp2, !state, tensor<512xbf16>) -> (tensor<1x512xbf16>, !cmp2, !state)
    %ik = "dsv4.matmul"(%ck, %index_wk) : (tensor<1x512xbf16>, tensor<512x128xbf16>) -> tensor<1x128xbf16>
    %ic.1, %ics.1 = "dsv4.index_write"(%ik, %rope_pair, %ic, %ics, %index_norm_weight) {scope = "seq"} : (tensor<1x128xbf16>, !rope, !idx2, !idxs2, tensor<128xbf16>) -> (!idx2, !idxs2)
    %sel = "dsv4.index_topk"(%iqp, %iqp.s, %iw, %ic.1, %ics.1) {scope = "seq", k = 512, rows = 65536} : (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>, tensor<1x32xbf16>, !idx2, !idxs2) -> tensor<512xi32>
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %sel, %wc.1, %cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L14.window_cache = %wc.1 : !win
    ml_program.global_store @L14.compressed_cache = %cc.1 : !cmp2
    ml_program.global_store @L14.index_cache = %ic.1 : !idx2
    ml_program.global_store @L14.index_cache_scale = %ics.1 : !idxs2
    ml_program.global_store @L14.state_cache = %sc.1 : !state
    return %h_out, %m_out, %cc.1, %sel : !hc, !hcm, !cmp2, tensor<512xi32>
  }

  func.func private @layer_15(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L14.cc.1: !cmp2, %L14.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 2, dsv4.kv_source = "L14", dsv4.index_source = "L14"} {
    %hc_attn_fn = ml_program.global_load_const @L15.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L15.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L15.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L15.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L15.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L15.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L15.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L15.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L15.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L15.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L15.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L15.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L15.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L15.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L15.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L15.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L15.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L15.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L15.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L15.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L15.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L15.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L15.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L15.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L15.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L15.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L15.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L15.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L15.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L15.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L15.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L15.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L15.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L15.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L15.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L15.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L14.sel, %wc.1, %L14.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L15.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_16(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L14.cc.1: !cmp2, %L14.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 2, dsv4.kv_source = "L14", dsv4.index_source = "L14"} {
    %hc_attn_fn = ml_program.global_load_const @L16.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L16.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L16.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L16.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L16.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L16.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L16.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L16.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L16.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L16.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L16.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L16.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L16.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L16.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L16.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L16.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L16.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L16.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L16.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L16.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L16.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L16.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L16.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L16.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L16.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L16.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L16.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L16.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L16.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L16.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L16.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L16.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L16.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L16.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L16.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L16.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L14.sel, %wc.1, %L14.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L16.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_17(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L14.cc.1: !cmp2, %L14.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 2, dsv4.kv_source = "L14", dsv4.index_source = "L14"} {
    %hc_attn_fn = ml_program.global_load_const @L17.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L17.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L17.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L17.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L17.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L17.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L17.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L17.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L17.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L17.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L17.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L17.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L17.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L17.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L17.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L17.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L17.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L17.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L17.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L17.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L17.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L17.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L17.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L17.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L17.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L17.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L17.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L17.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L17.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L17.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L17.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L17.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L17.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L17.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L17.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L17.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L14.sel, %wc.1, %L14.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L17.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_18(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L14.cc.1: !cmp2, %L14.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 2, dsv4.kv_source = "L14", dsv4.index_source = "L14"} {
    %hc_attn_fn = ml_program.global_load_const @L18.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L18.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L18.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L18.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L18.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L18.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L18.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L18.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L18.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L18.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L18.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L18.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L18.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L18.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L18.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L18.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L18.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L18.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L18.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L18.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L18.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L18.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L18.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L18.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L18.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L18.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L18.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L18.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L18.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L18.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L18.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L18.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L18.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L18.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L18.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L18.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L14.sel, %wc.1, %L14.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L18.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_19(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L14.cc.1: !cmp2, %L14.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 2, dsv4.kv_source = "L14", dsv4.index_source = "L14"} {
    %hc_attn_fn = ml_program.global_load_const @L19.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L19.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L19.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L19.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L19.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L19.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L19.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L19.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L19.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L19.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L19.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L19.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L19.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L19.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L19.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L19.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L19.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L19.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L19.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L19.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L19.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L19.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L19.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L19.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L19.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L19.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L19.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L19.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L19.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L19.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L19.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L19.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L19.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L19.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L19.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L19.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L14.sel, %wc.1, %L14.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp2, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L19.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_20(%h: !hc, %m: !hcm, %rope_cmp: !rope) -> (!hc, !hcm, !cmp1, tensor<512xi32>, tensor<2049xi32>, !idx1, !idxs1) attributes {dsv4.mode = "full", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L20"} {
    %hc_attn_fn = ml_program.global_load_const @L20.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L20.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L20.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L20.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L20.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L20.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L20.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L20.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L20.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L20.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L20.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L20.kv_norm_weight : tensor<512xbf16>
    %index_wq_b = ml_program.global_load_const @L20.index_wq_b : tensor<1280x4096xf8E4M3FN>
    %index_wq_b.s = ml_program.global_load_const @L20.index_wq_b_scale : tensor<40x4096xf8E8M0FNU>
    %index_weights_proj = ml_program.global_load_const @L20.index_weights_proj : tensor<5120x32xbf16>
    %c1a_compressor_wkv = ml_program.global_load_const @L20.c1a_compressor_wkv : tensor<5120x512xbf16>
    %compressor_norm_weight = ml_program.global_load_const @L20.compressor_norm_weight : tensor<512xbf16>
    %index_wk = ml_program.global_load_const @L20.index_wk : tensor<512x128xbf16>
    %index_norm_weight = ml_program.global_load_const @L20.index_norm_weight : tensor<128xbf16>
    %attn_sink = ml_program.global_load_const @L20.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L20.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L20.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L20.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L20.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L20.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L20.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L20.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L20.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L20.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L20.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L20.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L20.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L20.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L20.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L20.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L20.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L20.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L20.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L20.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L20.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L20.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L20.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L20.window_cache : !win
    %cc = ml_program.global_load @L20.compressed_cache : !cmp1
    %ic = ml_program.global_load @L20.index_cache : !idx1
    %ics = ml_program.global_load @L20.index_cache_scale : !idxs1
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %iq = "dsv4.matmul"(%qn, %qn.s, %index_wq_b, %index_wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x4096xf8E4M3FN>, tensor<40x4096xf8E8M0FNU>) -> tensor<1x4096xbf16>
    %iqp, %iqp.s = "dsv4.rope_quant"(%iq, %rope_cmp) : (tensor<1x4096xbf16>, !rope) -> (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>)
    %iw = "dsv4.matmul"(%xn_a, %index_weights_proj) : (!x, tensor<5120x32xbf16>) -> tensor<1x32xbf16>
    %ckv = "dsv4.matmul"(%xn_a, %c1a_compressor_wkv) : (!x, tensor<5120x512xbf16>) -> tensor<1x512xbf16>
    %ck, %cc.1 = "dsv4.compress_write"(%ckv, %rope_cmp, %cc, %compressor_norm_weight) {scope = "seq", ratio = 1} : (tensor<1x512xbf16>, !rope, !cmp1, tensor<512xbf16>) -> (tensor<1x512xbf16>, !cmp1)
    %ik = "dsv4.matmul"(%ck, %index_wk) : (tensor<1x512xbf16>, tensor<512x128xbf16>) -> tensor<1x128xbf16>
    %ic.1, %ics.1 = "dsv4.index_write"(%ik, %rope_cmp, %ic, %ics, %index_norm_weight) {scope = "seq"} : (tensor<1x128xbf16>, !rope, !idx1, !idxs1, tensor<128xbf16>) -> (!idx1, !idxs1)
    %sel, %cand = "dsv4.index_topk"(%iqp, %iqp.s, %iw, %ic.1, %ics.1) {scope = "seq", k = 512, rows = 131072} : (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>, tensor<1x32xbf16>, !idx1, !idxs1) -> (tensor<512xi32>, tensor<2049xi32>)
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %sel, %wc.1, %cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L20.window_cache = %wc.1 : !win
    ml_program.global_store @L20.compressed_cache = %cc.1 : !cmp1
    ml_program.global_store @L20.index_cache = %ic.1 : !idx1
    ml_program.global_store @L20.index_cache_scale = %ics.1 : !idxs1
    return %h_out, %m_out, %cc.1, %sel, %cand, %ic.1, %ics.1 : !hc, !hcm, !cmp1, tensor<512xi32>, tensor<2049xi32>, !idx1, !idxs1
  }

  func.func private @layer_21(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cc.1: !cmp1, %L20.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L20"} {
    %hc_attn_fn = ml_program.global_load_const @L21.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L21.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L21.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L21.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L21.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L21.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L21.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L21.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L21.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L21.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L21.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L21.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L21.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L21.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L21.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L21.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L21.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L21.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L21.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L21.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L21.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L21.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L21.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L21.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L21.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L21.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L21.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L21.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L21.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L21.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L21.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L21.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L21.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L21.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L21.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L21.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L20.sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L21.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_22(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cc.1: !cmp1, %L20.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L20"} {
    %hc_attn_fn = ml_program.global_load_const @L22.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L22.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L22.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L22.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L22.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L22.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L22.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L22.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L22.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L22.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L22.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L22.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L22.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L22.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L22.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L22.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L22.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L22.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L22.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L22.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L22.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L22.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L22.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L22.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L22.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L22.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L22.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L22.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L22.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L22.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L22.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L22.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L22.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L22.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L22.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L22.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L20.sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L22.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_23(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cc.1: !cmp1, %L20.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L20"} {
    %hc_attn_fn = ml_program.global_load_const @L23.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L23.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L23.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L23.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L23.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L23.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L23.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L23.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L23.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L23.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L23.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L23.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L23.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L23.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L23.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L23.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L23.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L23.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L23.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L23.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L23.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L23.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L23.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L23.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L23.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L23.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L23.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L23.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L23.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L23.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L23.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L23.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L23.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L23.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L23.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L23.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L20.sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L23.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_24(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cand: tensor<2049xi32>, %L20.cc.1: !cmp1, %L20.ic.1: !idx1, %L20.ics.1: !idxs1) -> (!hc, !hcm, tensor<512xi32>) attributes {dsv4.mode = "reindex", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L24"} {
    %hc_attn_fn = ml_program.global_load_const @L24.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L24.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L24.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L24.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L24.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L24.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L24.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L24.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L24.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L24.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L24.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L24.kv_norm_weight : tensor<512xbf16>
    %index_wq_b = ml_program.global_load_const @L24.index_wq_b : tensor<1280x4096xf8E4M3FN>
    %index_wq_b.s = ml_program.global_load_const @L24.index_wq_b_scale : tensor<40x4096xf8E8M0FNU>
    %index_weights_proj = ml_program.global_load_const @L24.index_weights_proj : tensor<5120x32xbf16>
    %attn_sink = ml_program.global_load_const @L24.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L24.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L24.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L24.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L24.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L24.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L24.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L24.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L24.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L24.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L24.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L24.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L24.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L24.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L24.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L24.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L24.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L24.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L24.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L24.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L24.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L24.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L24.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L24.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %iq = "dsv4.matmul"(%qn, %qn.s, %index_wq_b, %index_wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x4096xf8E4M3FN>, tensor<40x4096xf8E8M0FNU>) -> tensor<1x4096xbf16>
    %iqp, %iqp.s = "dsv4.rope_quant"(%iq, %rope_cmp) : (tensor<1x4096xbf16>, !rope) -> (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>)
    %iw = "dsv4.matmul"(%xn_a, %index_weights_proj) : (!x, tensor<5120x32xbf16>) -> tensor<1x32xbf16>
    %sel = "dsv4.index_topk"(%iqp, %iqp.s, %iw, %L20.ic.1, %L20.ics.1, %L20.cand) {scope = "seq", k = 512, rows = 16384} : (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>, tensor<1x32xbf16>, !idx1, !idxs1, tensor<2049xi32>) -> tensor<512xi32>
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L24.window_cache = %wc.1 : !win
    return %h_out, %m_out, %sel : !hc, !hcm, tensor<512xi32>
  }

  func.func private @layer_25(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cc.1: !cmp1, %L24.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L24"} {
    %hc_attn_fn = ml_program.global_load_const @L25.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L25.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L25.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L25.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L25.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L25.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L25.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L25.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L25.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L25.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L25.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L25.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L25.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L25.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L25.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L25.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L25.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L25.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L25.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L25.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L25.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L25.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L25.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L25.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L25.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L25.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L25.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L25.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L25.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L25.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L25.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L25.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L25.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L25.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L25.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L25.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L24.sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L25.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_26(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cc.1: !cmp1, %L24.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L24"} {
    %hc_attn_fn = ml_program.global_load_const @L26.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L26.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L26.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L26.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L26.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L26.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L26.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L26.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L26.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L26.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L26.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L26.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L26.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L26.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L26.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L26.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L26.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L26.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L26.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L26.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L26.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L26.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L26.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L26.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L26.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L26.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L26.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L26.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L26.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L26.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L26.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L26.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L26.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L26.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L26.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L26.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L24.sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L26.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_27(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cc.1: !cmp1, %L24.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L24"} {
    %hc_attn_fn = ml_program.global_load_const @L27.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L27.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L27.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L27.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L27.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L27.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L27.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L27.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L27.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L27.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L27.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L27.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L27.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L27.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L27.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L27.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L27.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L27.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L27.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L27.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L27.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L27.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L27.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L27.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L27.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L27.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L27.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L27.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L27.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L27.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L27.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L27.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L27.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L27.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L27.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L27.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L24.sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L27.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_28(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cand: tensor<2049xi32>, %L20.cc.1: !cmp1, %L20.ic.1: !idx1, %L20.ics.1: !idxs1) -> (!hc, !hcm, tensor<512xi32>) attributes {dsv4.mode = "reindex", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L28"} {
    %hc_attn_fn = ml_program.global_load_const @L28.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L28.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L28.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L28.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L28.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L28.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L28.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L28.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L28.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L28.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L28.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L28.kv_norm_weight : tensor<512xbf16>
    %index_wq_b = ml_program.global_load_const @L28.index_wq_b : tensor<1280x4096xf8E4M3FN>
    %index_wq_b.s = ml_program.global_load_const @L28.index_wq_b_scale : tensor<40x4096xf8E8M0FNU>
    %index_weights_proj = ml_program.global_load_const @L28.index_weights_proj : tensor<5120x32xbf16>
    %attn_sink = ml_program.global_load_const @L28.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L28.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L28.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L28.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L28.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L28.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L28.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L28.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L28.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L28.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L28.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L28.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L28.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L28.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L28.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L28.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L28.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L28.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L28.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L28.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L28.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L28.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L28.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L28.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %iq = "dsv4.matmul"(%qn, %qn.s, %index_wq_b, %index_wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x4096xf8E4M3FN>, tensor<40x4096xf8E8M0FNU>) -> tensor<1x4096xbf16>
    %iqp, %iqp.s = "dsv4.rope_quant"(%iq, %rope_cmp) : (tensor<1x4096xbf16>, !rope) -> (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>)
    %iw = "dsv4.matmul"(%xn_a, %index_weights_proj) : (!x, tensor<5120x32xbf16>) -> tensor<1x32xbf16>
    %sel = "dsv4.index_topk"(%iqp, %iqp.s, %iw, %L20.ic.1, %L20.ics.1, %L20.cand) {scope = "seq", k = 512, rows = 16384} : (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>, tensor<1x32xbf16>, !idx1, !idxs1, tensor<2049xi32>) -> tensor<512xi32>
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L28.window_cache = %wc.1 : !win
    return %h_out, %m_out, %sel : !hc, !hcm, tensor<512xi32>
  }

  func.func private @layer_29(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cc.1: !cmp1, %L28.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L28"} {
    %hc_attn_fn = ml_program.global_load_const @L29.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L29.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L29.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L29.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L29.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L29.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L29.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L29.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L29.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L29.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L29.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L29.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L29.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L29.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L29.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L29.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L29.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L29.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L29.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L29.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L29.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L29.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L29.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L29.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L29.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L29.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L29.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L29.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L29.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L29.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L29.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L29.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L29.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L29.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L29.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L29.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L28.sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L29.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_30(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cc.1: !cmp1, %L28.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L28"} {
    %hc_attn_fn = ml_program.global_load_const @L30.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L30.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L30.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L30.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L30.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L30.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L30.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L30.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L30.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L30.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L30.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L30.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L30.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L30.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L30.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L30.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L30.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L30.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L30.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L30.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L30.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L30.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L30.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L30.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L30.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L30.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L30.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L30.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L30.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L30.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L30.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L30.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L30.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L30.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L30.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L30.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L28.sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L30.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_31(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cc.1: !cmp1, %L28.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L28"} {
    %hc_attn_fn = ml_program.global_load_const @L31.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L31.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L31.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L31.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L31.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L31.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L31.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L31.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L31.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L31.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L31.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L31.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L31.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L31.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L31.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L31.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L31.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L31.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L31.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L31.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L31.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L31.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L31.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L31.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L31.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L31.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L31.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L31.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L31.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L31.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L31.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L31.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L31.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L31.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L31.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L31.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L28.sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L31.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_32(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cand: tensor<2049xi32>, %L20.cc.1: !cmp1, %L20.ic.1: !idx1, %L20.ics.1: !idxs1) -> (!hc, !hcm, tensor<512xi32>) attributes {dsv4.mode = "reindex", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L32"} {
    %hc_attn_fn = ml_program.global_load_const @L32.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L32.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L32.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L32.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L32.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L32.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L32.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L32.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L32.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L32.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L32.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L32.kv_norm_weight : tensor<512xbf16>
    %index_wq_b = ml_program.global_load_const @L32.index_wq_b : tensor<1280x4096xf8E4M3FN>
    %index_wq_b.s = ml_program.global_load_const @L32.index_wq_b_scale : tensor<40x4096xf8E8M0FNU>
    %index_weights_proj = ml_program.global_load_const @L32.index_weights_proj : tensor<5120x32xbf16>
    %attn_sink = ml_program.global_load_const @L32.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L32.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L32.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L32.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L32.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L32.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L32.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L32.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L32.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L32.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L32.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L32.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L32.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L32.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L32.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L32.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L32.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L32.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L32.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L32.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L32.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L32.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L32.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L32.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %iq = "dsv4.matmul"(%qn, %qn.s, %index_wq_b, %index_wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x4096xf8E4M3FN>, tensor<40x4096xf8E8M0FNU>) -> tensor<1x4096xbf16>
    %iqp, %iqp.s = "dsv4.rope_quant"(%iq, %rope_cmp) : (tensor<1x4096xbf16>, !rope) -> (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>)
    %iw = "dsv4.matmul"(%xn_a, %index_weights_proj) : (!x, tensor<5120x32xbf16>) -> tensor<1x32xbf16>
    %sel = "dsv4.index_topk"(%iqp, %iqp.s, %iw, %L20.ic.1, %L20.ics.1, %L20.cand) {scope = "seq", k = 512, rows = 16384} : (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>, tensor<1x32xbf16>, !idx1, !idxs1, tensor<2049xi32>) -> tensor<512xi32>
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L32.window_cache = %wc.1 : !win
    return %h_out, %m_out, %sel : !hc, !hcm, tensor<512xi32>
  }

  func.func private @layer_33(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cc.1: !cmp1, %L32.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L32"} {
    %hc_attn_fn = ml_program.global_load_const @L33.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L33.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L33.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L33.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L33.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L33.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L33.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L33.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L33.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L33.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L33.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L33.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L33.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L33.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L33.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L33.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L33.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L33.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L33.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L33.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L33.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L33.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L33.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L33.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L33.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L33.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L33.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L33.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L33.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L33.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L33.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L33.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L33.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L33.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L33.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L33.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L32.sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L33.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_34(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cc.1: !cmp1, %L32.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L32"} {
    %hc_attn_fn = ml_program.global_load_const @L34.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L34.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L34.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L34.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L34.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L34.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L34.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L34.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L34.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L34.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L34.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L34.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L34.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L34.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L34.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L34.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L34.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L34.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L34.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L34.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L34.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L34.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L34.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L34.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L34.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L34.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L34.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L34.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L34.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L34.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L34.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L34.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L34.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L34.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L34.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L34.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L32.sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L34.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_35(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cc.1: !cmp1, %L32.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L32"} {
    %hc_attn_fn = ml_program.global_load_const @L35.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L35.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L35.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L35.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L35.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L35.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L35.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L35.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L35.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L35.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L35.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L35.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L35.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L35.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L35.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L35.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L35.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L35.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L35.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L35.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L35.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L35.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L35.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L35.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L35.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L35.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L35.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L35.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L35.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L35.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L35.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L35.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L35.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L35.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L35.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L35.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L32.sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L35.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_36(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cand: tensor<2049xi32>, %L20.cc.1: !cmp1, %L20.ic.1: !idx1, %L20.ics.1: !idxs1) -> (!hc, !hcm, tensor<512xi32>) attributes {dsv4.mode = "reindex", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L36"} {
    %hc_attn_fn = ml_program.global_load_const @L36.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L36.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L36.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L36.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L36.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L36.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L36.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L36.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L36.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L36.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L36.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L36.kv_norm_weight : tensor<512xbf16>
    %index_wq_b = ml_program.global_load_const @L36.index_wq_b : tensor<1280x4096xf8E4M3FN>
    %index_wq_b.s = ml_program.global_load_const @L36.index_wq_b_scale : tensor<40x4096xf8E8M0FNU>
    %index_weights_proj = ml_program.global_load_const @L36.index_weights_proj : tensor<5120x32xbf16>
    %attn_sink = ml_program.global_load_const @L36.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L36.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L36.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L36.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L36.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L36.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L36.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L36.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L36.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L36.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L36.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L36.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L36.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L36.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L36.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L36.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L36.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L36.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L36.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L36.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L36.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L36.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L36.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L36.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %iq = "dsv4.matmul"(%qn, %qn.s, %index_wq_b, %index_wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x4096xf8E4M3FN>, tensor<40x4096xf8E8M0FNU>) -> tensor<1x4096xbf16>
    %iqp, %iqp.s = "dsv4.rope_quant"(%iq, %rope_cmp) : (tensor<1x4096xbf16>, !rope) -> (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>)
    %iw = "dsv4.matmul"(%xn_a, %index_weights_proj) : (!x, tensor<5120x32xbf16>) -> tensor<1x32xbf16>
    %sel = "dsv4.index_topk"(%iqp, %iqp.s, %iw, %L20.ic.1, %L20.ics.1, %L20.cand) {scope = "seq", k = 512, rows = 16384} : (tensor<32x128xf4E2M1FN>, tensor<32x4xf8E8M0FNU>, tensor<1x32xbf16>, !idx1, !idxs1, tensor<2049xi32>) -> tensor<512xi32>
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L36.window_cache = %wc.1 : !win
    return %h_out, %m_out, %sel : !hc, !hcm, tensor<512xi32>
  }

  func.func private @layer_37(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cc.1: !cmp1, %L36.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L36"} {
    %hc_attn_fn = ml_program.global_load_const @L37.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L37.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L37.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L37.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L37.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L37.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L37.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L37.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L37.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L37.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L37.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L37.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L37.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L37.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L37.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L37.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L37.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L37.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L37.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L37.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L37.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L37.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L37.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L37.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L37.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L37.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L37.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L37.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L37.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L37.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L37.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L37.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L37.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L37.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L37.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L37.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L36.sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L37.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_38(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cc.1: !cmp1, %L36.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L36"} {
    %hc_attn_fn = ml_program.global_load_const @L38.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L38.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L38.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L38.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L38.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L38.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L38.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L38.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L38.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L38.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L38.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L38.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L38.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L38.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L38.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L38.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L38.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L38.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L38.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L38.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L38.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L38.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L38.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L38.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L38.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L38.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L38.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L38.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L38.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L38.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L38.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L38.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L38.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L38.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L38.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L38.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L36.sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L38.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @layer_39(%h: !hc, %m: !hcm, %rope_cmp: !rope, %L20.cc.1: !cmp1, %L36.sel: tensor<512xi32>) -> (!hc, !hcm) attributes {dsv4.mode = "reuse", dsv4.ratio = 1, dsv4.kv_source = "L20", dsv4.index_source = "L36"} {
    %hc_attn_fn = ml_program.global_load_const @L39.hc_attn_fn : tensor<20480x24xf32>
    %hc_attn_scale = ml_program.global_load_const @L39.hc_attn_scale : tensor<3xf32>
    %hc_attn_base = ml_program.global_load_const @L39.hc_attn_base : tensor<24xf32>
    %attn_norm_weight = ml_program.global_load_const @L39.attn_norm_weight : tensor<5120xbf16>
    %wq_a = ml_program.global_load_const @L39.wq_a : tensor<5120x1280xf8E4M3FN>
    %wq_a.s = ml_program.global_load_const @L39.wq_a_scale : tensor<160x1280xf8E8M0FNU>
    %wkv = ml_program.global_load_const @L39.wkv : tensor<5120x512xf8E4M3FN>
    %wkv.s = ml_program.global_load_const @L39.wkv_scale : tensor<160x512xf8E8M0FNU>
    %q_norm_weight = ml_program.global_load_const @L39.q_norm_weight : tensor<1280xbf16>
    %wq_b = ml_program.global_load_const @L39.wq_b : tensor<1280x32768xf8E4M3FN>
    %wq_b.s = ml_program.global_load_const @L39.wq_b_scale : tensor<40x32768xf8E8M0FNU>
    %kv_norm_weight = ml_program.global_load_const @L39.kv_norm_weight : tensor<512xbf16>
    %attn_sink = ml_program.global_load_const @L39.attn_sink : tensor<64xf32>
    %wo_a = ml_program.global_load_const @L39.wo_a : tensor<8x4096x1024xf8E4M3FN>
    %wo_a.s = ml_program.global_load_const @L39.wo_a_scale : tensor<8x64x1024xi16>
    %wo_b = ml_program.global_load_const @L39.wo_b : tensor<8192x5120xf8E4M3FN>
    %wo_b.s = ml_program.global_load_const @L39.wo_b_scale : tensor<128x5120xi16>
    %hc_ffn_fn = ml_program.global_load_const @L39.hc_ffn_fn : tensor<20480x24xf32>
    %hc_ffn_scale = ml_program.global_load_const @L39.hc_ffn_scale : tensor<3xf32>
    %hc_ffn_base = ml_program.global_load_const @L39.hc_ffn_base : tensor<24xf32>
    %ffn_norm_weight = ml_program.global_load_const @L39.ffn_norm_weight : tensor<5120xbf16>
    %gate_weight = ml_program.global_load_const @L39.gate_weight : tensor<5120x384xbf16>
    %correction_bias = ml_program.global_load_const @L39.correction_bias : tensor<384xf32>
    %shared_w1 = ml_program.global_load_const @L39.shared_w1 : tensor<5120x2304xf8E4M3FN>
    %shared_w1.s = ml_program.global_load_const @L39.shared_w1_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w3 = ml_program.global_load_const @L39.shared_w3 : tensor<5120x2304xf8E4M3FN>
    %shared_w3.s = ml_program.global_load_const @L39.shared_w3_scale : tensor<160x2304xf8E8M0FNU>
    %shared_w2 = ml_program.global_load_const @L39.shared_w2 : tensor<2304x5120xf8E4M3FN>
    %shared_w2.s = ml_program.global_load_const @L39.shared_w2_scale : tensor<72x5120xf8E8M0FNU>
    %routed_w1 = ml_program.global_load_const @L39.routed_w1 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w1.s = ml_program.global_load_const @L39.routed_w1_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w3 = ml_program.global_load_const @L39.routed_w3 : tensor<384x5120x2304xf4E2M1FN>
    %routed_w3.s = ml_program.global_load_const @L39.routed_w3_scale : tensor<384x160x2304xf8E8M0FNU>
    %routed_w2 = ml_program.global_load_const @L39.routed_w2 : tensor<384x2304x5120xf4E2M1FN>
    %routed_w2.s = ml_program.global_load_const @L39.routed_w2_scale : tensor<384x72x5120xf8E8M0FNU>
    %wc = ml_program.global_load @L39.window_cache : !win
    %res_a, %mix_a, %xn_a, %xq_a, %xq_a.s = "dsv4.hc_pre"(%h, %m, %hc_attn_fn, %hc_attn_scale, %hc_attn_base, %attn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %qa = "dsv4.matmul"(%xq_a, %xq_a.s, %wq_a, %wq_a.s) : (!x8, !x8s, tensor<5120x1280xf8E4M3FN>, tensor<160x1280xf8E8M0FNU>) -> tensor<1x1280xbf16>
    %kv = "dsv4.matmul"(%xq_a, %xq_a.s, %wkv, %wkv.s) : (!x8, !x8s, tensor<5120x512xf8E4M3FN>, tensor<160x512xf8E8M0FNU>) -> tensor<1x512xbf16>
    %qn, %qn.s = "dsv4.rms_norm_quant"(%qa, %q_norm_weight) : (tensor<1x1280xbf16>, tensor<1280xbf16>) -> (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>)
    %q = "dsv4.matmul"(%qn, %qn.s, %wq_b, %wq_b.s) : (tensor<1x1280xf8E4M3FN>, tensor<1x40xf8E8M0FNU>, tensor<1280x32768xf8E4M3FN>, tensor<40x32768xf8E8M0FNU>) -> tensor<1x32768xbf16>
    %wc.1 = "dsv4.window_write"(%kv, %rope_cmp, %wc, %kv_norm_weight) {scope = "seq"} : (tensor<1x512xbf16>, !rope, !win, tensor<512xbf16>) -> !win
    %o, %o.s = "dsv4.sparse_attention"(%q, %rope_cmp, %L36.sel, %wc.1, %L20.cc.1, %attn_sink) {scope = "seq", window = 128, selected = 512} : (tensor<1x32768xbf16>, !rope, tensor<512xi32>, !win, !cmp1, tensor<64xf32>) -> (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>)
    %oa, %oa.s = "dsv4.grouped_matmul"(%o, %o.s, %wo_a, %wo_a.s) {groups = 8} : (tensor<1x32768xf8E4M3FN>, tensor<1x1024xf8E8M0FNU>, tensor<8x4096x1024xf8E4M3FN>, tensor<8x64x1024xi16>) -> (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>)
    %ob = "dsv4.matmul"(%oa, %oa.s, %wo_b, %wo_b.s) : (tensor<1x8192xf8E4M3FN>, tensor<1x256xf8E8M0FNU>, tensor<8192x5120xf8E4M3FN>, tensor<128x5120xi16>) -> !x
    %hm, %mm = "dsv4.hc_post"(%ob, %res_a, %mix_a) : (!x, !res, !mixes) -> (!hc, !hcm)
    %res_f, %mix_f, %xn_f, %xq_f, %xq_f.s = "dsv4.hc_pre"(%hm, %mm, %hc_ffn_fn, %hc_ffn_scale, %hc_ffn_base, %ffn_norm_weight) : (!hc, !hcm, tensor<20480x24xf32>, tensor<3xf32>, tensor<24xf32>, tensor<5120xbf16>) -> (!res, !mixes, !x, !x8, !x8s)
    %xm, %xm.s, %topi, %topw = "dsv4.router"(%xn_f, %gate_weight, %correction_bias) {top = 6} : (!x, tensor<5120x384xbf16>, tensor<384xf32>) -> (!x8, !x8s, tensor<6xi32>, tensor<6xf32>)
    %xr, %xr.s, %eid, %ew = "dsv4.dispatch"(%xm, %xm.s, %topi, %topw) {routes = 6} : (!x8, !x8s, tensor<6xi32>, tensor<6xf32>) -> (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<6xf32>)
    %s1 = "dsv4.matmul"(%xm, %xm.s, %shared_w1, %shared_w1.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %s3 = "dsv4.matmul"(%xm, %xm.s, %shared_w3, %shared_w3.s) {scope = "shared"} : (!x8, !x8s, tensor<5120x2304xf8E4M3FN>, tensor<160x2304xf8E8M0FNU>) -> tensor<1x2304xbf16>
    %sa, %sa.s = "dsv4.swiglu_quant"(%s1, %s3) {scope = "shared"} : (tensor<1x2304xbf16>, tensor<1x2304xbf16>) -> (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>)
    %ys = "dsv4.matmul"(%sa, %sa.s, %shared_w2, %shared_w2.s) {scope = "shared"} : (tensor<1x2304xf8E4M3FN>, tensor<1x72xf8E8M0FNU>, tensor<2304x5120xf8E4M3FN>, tensor<72x5120xf8E8M0FNU>) -> !x
    %r1 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w1, %routed_w1.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %r3 = "dsv4.expert_matmul"(%xr, %xr.s, %eid, %routed_w3, %routed_w3.s) {scope = "routed"} : (tensor<6x5120xf8E4M3FN>, tensor<6x160xf8E8M0FNU>, tensor<6xi32>, tensor<384x5120x2304xf4E2M1FN>, tensor<384x160x2304xf8E8M0FNU>) -> tensor<6x2304xbf16>
    %ra, %ra.s = "dsv4.swiglu_quant"(%r1, %r3, %ew) {scope = "routed"} : (tensor<6x2304xbf16>, tensor<6x2304xbf16>, tensor<6xf32>) -> (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>)
    %yr = "dsv4.expert_matmul"(%ra, %ra.s, %eid, %routed_w2, %routed_w2.s) {scope = "routed"} : (tensor<6x2304xf8E4M3FN>, tensor<6x72xf8E8M0FNU>, tensor<6xi32>, tensor<384x2304x5120xf4E2M1FN>, tensor<384x72x5120xf8E8M0FNU>) -> tensor<6x5120xbf16>
    %moe = "dsv4.combine"(%ys, %yr) {routes = 6} : (!x, tensor<6x5120xbf16>) -> !x
    %h_out, %m_out = "dsv4.hc_post"(%moe, %res_f, %mix_f) : (!x, !res, !mixes) -> (!hc, !hcm)
    ml_program.global_store @L39.window_cache = %wc.1 : !win
    return %h_out, %m_out : !hc, !hcm
  }

  func.func private @output(%h: !hc, %m: !hcm) -> tensor<1x129280xf32> {
    %final_norm_weight = ml_program.global_load_const @output.final_norm_weight : tensor<5120xbf16>
    %lm_head = ml_program.global_load_const @output.lm_head : tensor<5120x129280xbf16>
    %hf = "dsv4.hc_collapse_norm"(%h, %m, %final_norm_weight) : (!hc, !hcm, tensor<5120xbf16>) -> !x
    %logits = "dsv4.matmul"(%hf, %lm_head) : (!x, tensor<5120x129280xbf16>) -> tensor<1x129280xf32>
    return %logits : tensor<1x129280xf32>
  }

  // 解码一步：依次调用各块；跨层的选择结果、候选块和更新后的缓存通过返回值传给后续层
  func.func @decode_step(%token: tensor<1xi64>, %position: tensor<1xi32>, %history: tensor<4xi32>) -> tensor<1x129280xf32> {
    %h0, %m0, %rope_base, %rope_cmp, %rope_pair, %hash_l1, %hash_l14 = func.call @input(%token, %position, %history) : (tensor<1xi64>, tensor<1xi32>, tensor<4xi32>) -> (!hc, !hcm, !rope, !rope, !rope, tensor<24xi32>, tensor<24xi32>)
    %h1, %m1 = func.call @layer_0(%h0, %m0, %rope_base) : (!hc, !hcm, !rope) -> (!hc, !hcm)
    %h2, %m2 = func.call @layer_1(%h1, %m1, %rope_base, %hash_l1) : (!hc, !hcm, !rope, tensor<24xi32>) -> (!hc, !hcm)
    %h3, %m3, %L2.cc.1, %L2.sel = func.call @layer_2(%h2, %m2, %rope_cmp, %rope_pair) : (!hc, !hcm, !rope, !rope) -> (!hc, !hcm, !cmp2, tensor<512xi32>)
    %h4, %m4 = func.call @layer_3(%h3, %m3, %rope_cmp, %L2.cc.1, %L2.sel) : (!hc, !hcm, !rope, !cmp2, tensor<512xi32>) -> (!hc, !hcm)
    %h5, %m5 = func.call @layer_4(%h4, %m4, %rope_cmp, %L2.cc.1, %L2.sel) : (!hc, !hcm, !rope, !cmp2, tensor<512xi32>) -> (!hc, !hcm)
    %h6, %m6 = func.call @layer_5(%h5, %m5, %rope_cmp, %L2.cc.1, %L2.sel) : (!hc, !hcm, !rope, !cmp2, tensor<512xi32>) -> (!hc, !hcm)
    %h7, %m7 = func.call @layer_6(%h6, %m6, %rope_cmp, %L2.cc.1, %L2.sel) : (!hc, !hcm, !rope, !cmp2, tensor<512xi32>) -> (!hc, !hcm)
    %h8, %m8 = func.call @layer_7(%h7, %m7, %rope_cmp, %L2.cc.1, %L2.sel) : (!hc, !hcm, !rope, !cmp2, tensor<512xi32>) -> (!hc, !hcm)
    %h9, %m9, %L8.cc.1, %L8.sel = func.call @layer_8(%h8, %m8, %rope_cmp, %rope_pair) : (!hc, !hcm, !rope, !rope) -> (!hc, !hcm, !cmp2, tensor<512xi32>)
    %h10, %m10 = func.call @layer_9(%h9, %m9, %rope_cmp, %L8.cc.1, %L8.sel) : (!hc, !hcm, !rope, !cmp2, tensor<512xi32>) -> (!hc, !hcm)
    %h11, %m11 = func.call @layer_10(%h10, %m10, %rope_cmp, %L8.cc.1, %L8.sel) : (!hc, !hcm, !rope, !cmp2, tensor<512xi32>) -> (!hc, !hcm)
    %h12, %m12 = func.call @layer_11(%h11, %m11, %rope_cmp, %L8.cc.1, %L8.sel) : (!hc, !hcm, !rope, !cmp2, tensor<512xi32>) -> (!hc, !hcm)
    %h13, %m13 = func.call @layer_12(%h12, %m12, %rope_cmp, %L8.cc.1, %L8.sel) : (!hc, !hcm, !rope, !cmp2, tensor<512xi32>) -> (!hc, !hcm)
    %h14, %m14 = func.call @layer_13(%h13, %m13, %rope_cmp, %L8.cc.1, %L8.sel) : (!hc, !hcm, !rope, !cmp2, tensor<512xi32>) -> (!hc, !hcm)
    %h15, %m15, %L14.cc.1, %L14.sel = func.call @layer_14(%h14, %m14, %rope_cmp, %rope_pair, %hash_l14) : (!hc, !hcm, !rope, !rope, tensor<24xi32>) -> (!hc, !hcm, !cmp2, tensor<512xi32>)
    %h16, %m16 = func.call @layer_15(%h15, %m15, %rope_cmp, %L14.cc.1, %L14.sel) : (!hc, !hcm, !rope, !cmp2, tensor<512xi32>) -> (!hc, !hcm)
    %h17, %m17 = func.call @layer_16(%h16, %m16, %rope_cmp, %L14.cc.1, %L14.sel) : (!hc, !hcm, !rope, !cmp2, tensor<512xi32>) -> (!hc, !hcm)
    %h18, %m18 = func.call @layer_17(%h17, %m17, %rope_cmp, %L14.cc.1, %L14.sel) : (!hc, !hcm, !rope, !cmp2, tensor<512xi32>) -> (!hc, !hcm)
    %h19, %m19 = func.call @layer_18(%h18, %m18, %rope_cmp, %L14.cc.1, %L14.sel) : (!hc, !hcm, !rope, !cmp2, tensor<512xi32>) -> (!hc, !hcm)
    %h20, %m20 = func.call @layer_19(%h19, %m19, %rope_cmp, %L14.cc.1, %L14.sel) : (!hc, !hcm, !rope, !cmp2, tensor<512xi32>) -> (!hc, !hcm)
    %h21, %m21, %L20.cc.1, %L20.sel, %L20.cand, %L20.ic.1, %L20.ics.1 = func.call @layer_20(%h20, %m20, %rope_cmp) : (!hc, !hcm, !rope) -> (!hc, !hcm, !cmp1, tensor<512xi32>, tensor<2049xi32>, !idx1, !idxs1)
    %h22, %m22 = func.call @layer_21(%h21, %m21, %rope_cmp, %L20.cc.1, %L20.sel) : (!hc, !hcm, !rope, !cmp1, tensor<512xi32>) -> (!hc, !hcm)
    %h23, %m23 = func.call @layer_22(%h22, %m22, %rope_cmp, %L20.cc.1, %L20.sel) : (!hc, !hcm, !rope, !cmp1, tensor<512xi32>) -> (!hc, !hcm)
    %h24, %m24 = func.call @layer_23(%h23, %m23, %rope_cmp, %L20.cc.1, %L20.sel) : (!hc, !hcm, !rope, !cmp1, tensor<512xi32>) -> (!hc, !hcm)
    %h25, %m25, %L24.sel = func.call @layer_24(%h24, %m24, %rope_cmp, %L20.cand, %L20.cc.1, %L20.ic.1, %L20.ics.1) : (!hc, !hcm, !rope, tensor<2049xi32>, !cmp1, !idx1, !idxs1) -> (!hc, !hcm, tensor<512xi32>)
    %h26, %m26 = func.call @layer_25(%h25, %m25, %rope_cmp, %L20.cc.1, %L24.sel) : (!hc, !hcm, !rope, !cmp1, tensor<512xi32>) -> (!hc, !hcm)
    %h27, %m27 = func.call @layer_26(%h26, %m26, %rope_cmp, %L20.cc.1, %L24.sel) : (!hc, !hcm, !rope, !cmp1, tensor<512xi32>) -> (!hc, !hcm)
    %h28, %m28 = func.call @layer_27(%h27, %m27, %rope_cmp, %L20.cc.1, %L24.sel) : (!hc, !hcm, !rope, !cmp1, tensor<512xi32>) -> (!hc, !hcm)
    %h29, %m29, %L28.sel = func.call @layer_28(%h28, %m28, %rope_cmp, %L20.cand, %L20.cc.1, %L20.ic.1, %L20.ics.1) : (!hc, !hcm, !rope, tensor<2049xi32>, !cmp1, !idx1, !idxs1) -> (!hc, !hcm, tensor<512xi32>)
    %h30, %m30 = func.call @layer_29(%h29, %m29, %rope_cmp, %L20.cc.1, %L28.sel) : (!hc, !hcm, !rope, !cmp1, tensor<512xi32>) -> (!hc, !hcm)
    %h31, %m31 = func.call @layer_30(%h30, %m30, %rope_cmp, %L20.cc.1, %L28.sel) : (!hc, !hcm, !rope, !cmp1, tensor<512xi32>) -> (!hc, !hcm)
    %h32, %m32 = func.call @layer_31(%h31, %m31, %rope_cmp, %L20.cc.1, %L28.sel) : (!hc, !hcm, !rope, !cmp1, tensor<512xi32>) -> (!hc, !hcm)
    %h33, %m33, %L32.sel = func.call @layer_32(%h32, %m32, %rope_cmp, %L20.cand, %L20.cc.1, %L20.ic.1, %L20.ics.1) : (!hc, !hcm, !rope, tensor<2049xi32>, !cmp1, !idx1, !idxs1) -> (!hc, !hcm, tensor<512xi32>)
    %h34, %m34 = func.call @layer_33(%h33, %m33, %rope_cmp, %L20.cc.1, %L32.sel) : (!hc, !hcm, !rope, !cmp1, tensor<512xi32>) -> (!hc, !hcm)
    %h35, %m35 = func.call @layer_34(%h34, %m34, %rope_cmp, %L20.cc.1, %L32.sel) : (!hc, !hcm, !rope, !cmp1, tensor<512xi32>) -> (!hc, !hcm)
    %h36, %m36 = func.call @layer_35(%h35, %m35, %rope_cmp, %L20.cc.1, %L32.sel) : (!hc, !hcm, !rope, !cmp1, tensor<512xi32>) -> (!hc, !hcm)
    %h37, %m37, %L36.sel = func.call @layer_36(%h36, %m36, %rope_cmp, %L20.cand, %L20.cc.1, %L20.ic.1, %L20.ics.1) : (!hc, !hcm, !rope, tensor<2049xi32>, !cmp1, !idx1, !idxs1) -> (!hc, !hcm, tensor<512xi32>)
    %h38, %m38 = func.call @layer_37(%h37, %m37, %rope_cmp, %L20.cc.1, %L36.sel) : (!hc, !hcm, !rope, !cmp1, tensor<512xi32>) -> (!hc, !hcm)
    %h39, %m39 = func.call @layer_38(%h38, %m38, %rope_cmp, %L20.cc.1, %L36.sel) : (!hc, !hcm, !rope, !cmp1, tensor<512xi32>) -> (!hc, !hcm)
    %h40, %m40 = func.call @layer_39(%h39, %m39, %rope_cmp, %L20.cc.1, %L36.sel) : (!hc, !hcm, !rope, !cmp1, tensor<512xi32>) -> (!hc, !hcm)
    %logits = func.call @output(%h40, %m40) : (!hc, !hcm) -> tensor<1x129280xf32>
    return %logits : tensor<1x129280xf32>
  }
}
