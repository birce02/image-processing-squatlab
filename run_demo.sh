#!/usr/bin/env bash
cd "$(dirname "$0")"
python run.py --reference data/videos/ceacf42d27dc.mp4 --user data/videos/6a098baef63d.mp4 --user-range 0 210 --out outputs/demo
