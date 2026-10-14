"""Kiln's DSP library: small ``@njit`` units the compiled voices are built from.

Every unit is a plain function with its state passed in explicitly, so the
same code runs inside the audio kernel (state in the shared block) and in a
test (state in a small NumPy array). Stateful units take ``(st, o, ...)``:
``st`` is a float64 array and ``o`` the offset of the unit's first state slot;
each unit's docstring lists how many slots it uses. Nothing here allocates,
locks or touches Python objects, so every unit is safe on the audio thread.

- ``osc``: sine, PolyBLEP saw and pulse (PWM), PolyBLAMP triangle, white and
  pink noise, bounded analog drift.
- ``filter``: Zavalishin's TPT state-variable filter and a Moog-style ladder
  with saturation in the feedback path, STK-style one-pole and DC blocker, and
  the polyphase half-band decimator the oversampled voice ends with.
- ``env``: ADSR with exponential RC segments, and a one-pole glide coefficient.
- ``lfo``: sine, triangle, saw, square and sample-and-hold.
- ``delay``: STK's linearly interpolating delay line (``DelayL``).

Importing this package loads Numba: it is only imported by the kernel.
"""
