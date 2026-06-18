import math

URDF_LIMITS = {
    "joint1": (-2.0*math.pi,  2.0*math.pi),
    "joint2": (-2.61799,      2.61799),
    "joint3": (-0.061087,     5.235988),
    "joint4": (-2.0*math.pi,  2.0*math.pi),
    "joint5": (-2.1642,       2.1642),
    "joint6": (-2.0*math.pi,  2.0*math.pi),
}

# حدود آمنة للتجارب البحثية، مش حدود الروبوت القصوى
SAFE_LIMITS = {
    "joint1": (-0.50, 0.50),
    "joint2": (-0.60, 0.30),
    "joint3": ( 0.00, 0.70),
    "joint4": (-0.50, 0.50),
    "joint5": (-0.50, 0.50),
    "joint6": (-0.50, 0.50),
}

def check_safe(joint_name, value):
    lo, hi = SAFE_LIMITS[joint_name]
    if not (lo <= value <= hi):
        raise ValueError(
            f"{joint_name} command {value:.4f} outside SAFE range [{lo:.4f}, {hi:.4f}]"
        )
