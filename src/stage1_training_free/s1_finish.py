# -*- coding: utf-8 -*-
"""收尾守护：等测试集锚点跑完（日志出现 ALL_DONE），补跑失败帧锚点，然后跑测试集消融与报告。"""
import os, time, subprocess, sys
from s1_common import OUT
py = sys.executable
log = OUT / "logs" / "run_anchors_test.log"
while "ALL_DONE" not in log.read_text(encoding="utf-8", errors="ignore"):
    time.sleep(60)
env = dict(os.environ, PYTHONIOENCODING="utf-8", KMP_DUPLICATE_LIB_OK="TRUE")
with open(OUT / "logs" / "run_finish.log", "a", encoding="utf-8") as f:
    for split, ev in (("test", "1"), ("val", "3")):  # 失败帧补跑（已有的自动跳过）
        subprocess.run([py, "-u", "s1_anchors.py", "--split", split, "--every", ev, "--workers", "3", "--threads", "3"], stdout=f, stderr=f, env=env)
    subprocess.run([py, "-u", "s1_correct.py", "--split", "test", "--workers", "6", "--grid", "ablation", "--tag", "test_ablation"], stdout=f, stderr=f, env=env)
    subprocess.run([py, "-W", "ignore", "s1_report.py", "test_ablation"], stdout=f, stderr=f, env=env)
    f.write("FINISH_DONE\n")
