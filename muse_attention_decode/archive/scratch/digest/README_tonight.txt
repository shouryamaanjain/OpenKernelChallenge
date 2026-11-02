Tonight's digest commands (job ids from okc submit/check --json):
  okc status <job> --wait --json > /tmp/claude-1000/-home-ubuntu-okc-work-muse-attention-decode/73fb520a-ace5-4592-ac48-85ac159991e4/scratchpad/<job>.json
  python3 scratch/ab_score.py profiles/sub_ab118.<job>.log --ref=7     # dup = last column
  python3 scratch/ab_score.py profiles/sub_ab118b.<job>.log --ref=1    # dup = column 1
  python3 scratch/ab_score.py profiles/sub_ab119.<job>.log --ref=3     # dup (VAR67) = column 3
  python3 scratch/ab_score.py profiles/sub_ab120.<job>.log --ref=3     # dup (VAR67) = column 3
  python3 scratch/digest/regime.py profiles/sub_probe38.<job>.log
  grep P40 profiles/sub_probe40.<job>.log   (or: grep P41 profiles/sub_probe41.<job>.log -- probe41 replaces probe40)
  grep -E "^(speedup|tests)" profiles/sub_v499.<job>.txt ; same for v500
