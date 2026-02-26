# test-encodes-win
A significantly upgraded version of test-encodes.sh for Windows (in Python).

This script enables easy batch x264 encoding for testing common parameters.

# Features
* Allows testing x264 arguments with user-defined ranges and intervals. Can be used to test CRF, Qcomp, AQ-Mode, AQ-Strength, Psy-RDO, Psy-Trellis, Chroma QP offset, ip and pbratio, etc.
* Generates a vapoursynth script with all of the test outputs mapped to outputs for viewing and comparison in Vspreview.
* Supports parallel encoding of multiple jobs

# Requirements
This script is written for x264 and you will need to have Vapoursynth and VSpreview installed.

I have tested it with:
* Vapoursynth R73
* Vspreview 0.19.0
* x264 version shouldn't matter, unless you are using some ridiculously ancient build. I used x264 0.165.3222 b35605a.
