from setuptools import setup, find_packages

setup(
    name="gennbv_lab",
    version="0.1.0",
    description="GenNBV environment for Isaac Lab",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "isaaclab",  # Assumes isaaclab is installed in the environment
    ],
)
