"""jointlab: from gear design to legged-robot joint control.

Sub-packages
------------
- :mod:`jointlab.actuators` - BLDC motor, planetary / cycloidal / harmonic reducers,
  spur-gear strength, single-joint actuator dynamics and gear-ratio design sweeps.
- :mod:`jointlab.robot` - planar serial-chain model, kinematics, Jacobians,
  rigid-body dynamics, trajectories, controllers, Kalman filtering, closed-loop
  simulation with actuator models in the loop, and actuator sizing.
- :mod:`jointlab.viz` - matplotlib plots, GIF animation and Plotly web export.
"""

__version__ = "0.1.0"
