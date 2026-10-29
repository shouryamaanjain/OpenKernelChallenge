#!/bin/bash
cd /work/muse_bf16_proj
TL=1 timeout 1500 python scratch/agent_m128b/wqxtest.py unpooler:128:4:3:2:134610944 unpooler:128:4:3:2:134615040 unpooler:128:3:3:2:134615040 unpooler:128:4:3:2:143003648 unpooler:128:4:3:2:403046400 unpooler:100:4:3:2:134615040 pooler:128:4:3:4:134610944 pooler:128:4:3:4:134615040 pooler:100:4:3:4:134610944 pooler:128:4:3:2:134610944 pooler:128:4:3:2:134615040
