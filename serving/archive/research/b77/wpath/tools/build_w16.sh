#!/bin/bash
# build_w16.sh: layout probes and route_rows builds of the baseline (src_x13) and the w16 variants (src_w16).
# CPU only: CUDA_VISIBLE_DEVICES empty inside the container; every compile under nice -n 19 (cc.sh / probe.sh).
T=/work/serving/research/b77/wpath/tools
X="docker exec -e CUDA_VISIBLE_DEVICES= okc-serve bash"
# layout probes
$X $T/probe.sh src_x13 probe_x13
$X $T/probe.sh src_w16 probe_w16_ns3
$X $T/probe.sh src_w16 probe_w16_ns4 -DW16_NSLOT=4
$X $T/probe.sh src_w16 probe_w16_ns3_strict -DW16_STRICT_STAGING
# full builds (x13_route_rows is built by build.sh)
$X $T/cc.sh src_w16 route_rows w16_ns3_gs2
$X $T/cc.sh src_w16 route_rows w16_ns4_gs2 -DW16_NSLOT=4
$X $T/cc.sh src_w16 route_rows w16_ns3_gs1 -DW16_GS_WIDE=1
# lineinfo copies (SASS-identical to the plain builds; checked with the name-normalized diff) for source mapping
$X $T/cc.sh src_w16 route_rows w16_ns3_gs2_li -DW16_GS_WIDE=2 -lineinfo
$X $T/cc.sh src_w16 route_rows w16_ns3_gs1_li -DW16_GS_WIDE=1 -lineinfo
for t in w16_ns3_gs2_li w16_ns3_gs1_li; do
  $X -c "cd /work/serving/research/b77/wpath && nice -n 19 nvdisasm -gi -c build/$t.cubin > sass/$t.nvdisasm"
done
# register-split probes (extra): consumer 240 / support 24 and 232 / 40 (8 x 32 x RC + 4 x 32 x RS = 64,512 = 384 x 168)
$X $T/cc.sh src_w16 route_rows w16_ns3_gs2_r240 -DW16_REG_CONSUMER=240 -DW16_REG_SUPPORT=24
$X $T/cc.sh src_w16 route_rows w16_ns3_gs1_r240 -DW16_GS_WIDE=1 -DW16_REG_CONSUMER=240 -DW16_REG_SUPPORT=24
$X $T/cc.sh src_w16 route_rows w16_ns3_gs1_r232 -DW16_GS_WIDE=1 -DW16_REG_CONSUMER=232 -DW16_REG_SUPPORT=40
# the default-split w16 builds again after the macro edit (must be SASS-identical to the ones above)
$X $T/cc.sh src_w16 route_rows w16_ns3_gs2_re
