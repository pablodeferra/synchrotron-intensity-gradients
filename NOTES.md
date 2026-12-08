# Notes

1. Mean subtracted before the apodization: The gradient of (I - <I>) w is w grad I + (I - <I>) grad w,
   so subtracting the mean removes most of the false gradient that the apodization w adds near the edge.

2. Distance to the footprint edge from an Nside-256 copy: From the map's own Nside it is exact but slow
   (up to 23 min per map); from Nside 256 it takes ~30 s and is ~0.1 deg off, which changes ~0.1 % of the
   pixels kept by the edge cut (6-9 deg from the edge). From Nside 128 it would be twice as far off.

3. Pixel window in the smoothing filter: Roke smoothed his Q, U maps at Nside 512 and degraded them to
   Nside 128 (`ud_grade`): averaging over the Nside-128 pixels smooths them by the pixel window p_l(128).
   Our maps are made directly at Nside 128 from their a_lm, so p_l(128) is put in the filter to give every
   map the same beam.

4. Noise correlated on the beam scale: The noise level from each survey's papers is the rms at the
   beam, so the noise is drawn white per pixel and multiplied by the beam.

5. Fixed `noise_stream`: Each intensity map draws its noise from its own random stream, numbered in
   `config.py`, so adding or removing a map does not change the noise of the others.
