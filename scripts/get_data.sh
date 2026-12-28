#!/bin/bash
# Download the training and evaluation videos into data/.
#   DAVIS 2017 trainval (480p): evaluation clips + training videos        ~800 MB
#   YouTube-VOS 2019 valid + test, all frames (only with --ytvos)        ~12 GB, needs p7zip
# The datasets keep their own licences (DAVIS: see davischallenge.org; YouTube-VOS: CC BY 4.0
# annotations, videos from YouTube) and are not redistributed here.
set -e
mkdir -p data && cd data
if [ ! -d DAVIS ]; then
  curl -L --retry 5 -o davis.zip https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
  python -m zipfile -e davis.zip . && rm davis.zip
fi
[ "$1" = "--ytvos" ] || exit 0
# The official copies are on CodaLab / Google Drive; this is a Hugging Face mirror of the same 7z parts.
HF=https://huggingface.co/datasets/yinloonga/YouTube_VOS_2019/resolve/main
mkdir -p ytvos && cd ytvos
for p in valid_all_frames_zip/valid_all_frames.7z.001 valid_all_frames_zip/valid_all_frames.7z.002 \
         test_all_frames_zip/test_all_frames.7z.001 test_all_frames_zip/test_all_frames.7z.002; do
  [ -f "$(basename "$p")" ] || curl -L --retry 5 -o "$(basename "$p")" "$HF/$p"
done
for a in valid_all_frames test_all_frames; do
  [ -f $a.done ] && continue
  7z x -y -bd $a.7z.001 > /dev/null && rm -f $a.7z.*
  [ -f $a.zip ] && 7z x -y -bd $a.zip > /dev/null && rm -f $a.zip   # the parts wrap an inner zip
  touch $a.done
done
