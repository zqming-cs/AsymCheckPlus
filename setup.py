from setuptools import find_packages, setup
setup(
    name="asymcheck_lib",
    version="2.0",
    description="AsymCheck: Asymmetric Partitioned Checkpointing Framework",
    package_dir={"": "asymcheck"},
    packages=find_packages(where="asymcheck", include=("asymcheck_lib", "asymcheck_lib.*")),
)
