import numpy as np
from video_dedup.ffmpeg_utils import extract_gray_frames, probe_video

A = 'workplace/inputVideos/videosPart1/0cc42b8a-d952-4245-8b51-d1bab231c137.mp4'
B = 'workplace/inputVideos/videoPart2/02178089763780000000000000000000000ffffac190d888b5138.mp4'
fps = 12
a = probe_video(A)
b = probe_video(B)
win = min(5.0, a.duration, b.duration)
tail = extract_gray_frames(A, max(0, a.duration - win), win, fps, 64, 36)
head = extract_gray_frames(B, 0, win, fps, 64, 36)
mk = min(tail.shape[0], head.shape[0])
print('tail frames', tail.shape[0], 'head frames', head.shape[0], 'fps', fps)
res = []
for k in range(1, mk + 1):
    d = float(np.mean(np.abs(tail[-k:] - head[:k])))
    res.append((k, d))
res_sorted = sorted(res, key=lambda x: x[1])
print('--- best 8 alignments (k frames, ~sec, mean_diff) ---')
for k, d in res_sorted[:8]:
    print('  k=%2d  %.3fs  diff=%.5f' % (k, k / fps, d))
print('global min diff =', round(res_sorted[0][1], 5), 'at k=', res_sorted[0][0])
print('diff(A_last, B_first) =', round(float(np.mean(np.abs(tail[-1] - head[0]))), 5))
