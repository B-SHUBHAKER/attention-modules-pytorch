# Study report: attention modules

## The idea
A convolution treats every channel and every position equally. Attention learns a
gate in (0, 1) that scales channels (what to look at) or positions (where to look),
computed from the features themselves.

## Squeeze-and-excitation
Squeeze: global average pool gives one number per channel. Excite: a bottleneck MLP
(C -> C/r -> C) with a sigmoid gives one weight per channel. Cost is tiny compared
with the convolutions it wraps.

## CBAM
Channel branch: the same MLP on average-pooled and max-pooled descriptors, summed,
then sigmoid. Spatial branch: stack the mean and max over channels into a 2-channel
map, convolve with 7x7, sigmoid. Applied channel first, then spatial.

## ECA
Replaces SE's bottleneck with a 1-D convolution across neighbouring channels, so no
information is lost by reduction. The kernel size grows with log2(C).

## Questions to be ready for
1. Why does SE use a bottleneck, and what does ECA argue against it?
2. Why combine average and max pooling in CBAM?
3. Where would you insert these blocks in a ResNet or EfficientNet, and how would you show the gain is real (ablation, several seeds, a confidence interval)?
4. How does attention differ from a Transformer's self-attention?
