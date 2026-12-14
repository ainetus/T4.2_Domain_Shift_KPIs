import os
import setuptools
from setuptools import setup


def get_version(rel_path="domain_shift_kpis/__init__.py"):
    """Read ``__version__`` without importing the package (and its dependencies)."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, rel_path), encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("__version__"):
                delim = '"' if '"' in line else "'"
                return line.split(delim)[1]
    raise RuntimeError("Unable to find version string.")

def get_data_files(directory):
    my_list = []
    for dirpath,_,filenames in os.walk(directory):
        for f in filenames:
            my_list.append((dirpath, [os.path.join(dirpath,f)]))
    return my_list

pkgs = {
    "required": [
        "numpy<2",
        "gymnasium>=0.28,<1.0",
    ],
    "extras": {
        "powergrid": [
            "grid2op==1.10.5",
            "pybind11>=2.8.1",
            "lightsim2grid>=0.10.3",
            "numba>=0.62.1",
            "protobuf>=4.25.9",
            "pandapower>=2.14.11",
            "pandas>=2.3.3",
            "jupyter",
            "lxml==6.0.2",
            "tensorflow>=2.8.1",
            "torch>=2.0.1",
            "imageio>=2.34.0",
            "plotly",
            "tensorboard>=2.12.3",
            "l2rpn_baselines>=0.8.0",
            "stable-baselines3>=2.7.0",
            "stable-baselines3[extra]",
        ],
        "railway": [
            # see envs/railway.yml (CPU torch, pinned versions)
            "flatland-rl==4.2.6",
            "torch>=2.6",
        ],
        "atm": [
            "BlueSky"  
        ],
        "test": [
            "pytest",
            "pytest-cov",
            "pytest-html",
            "pytest-metadata",
            "ipykernel",
            "pylint",
            "pylint-exit",
            "jupytext"
        ],
        "docker": [
            "grid2op==1.12.1",
            "pybind11==2.8.1",
            "lightsim2grid==0.10.3",
            "numba==0.62.1",
            "protobuf==6.33.0",
            "pandapower==3.2.0",
            "pandas==2.3.3",
            "jupyter",
            "lxml==6.0.2",
            "tensorboard==2.20.0",
            "l2rpn_baselines==0.8.0",
            "stable-baselines3==2.7.0",
            "stable-baselines3[extra]",
        ]
    }
}

pkgs["extras"]["test"] += pkgs["required"]

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(name='domain_shift_kpis',
      version=get_version(),
      description='Domain shift KPIs',
      long_description=long_description,
      long_description_content_type="text/markdown",
      classifiers=[
          'Development Status :: 4 - Beta',
          'Programming Language :: Python :: 3.8',
          'Programming Language :: Python :: 3.9',
          'Programming Language :: Python :: 3.10',
          "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)",
          "Intended Audience :: Developers",
          "Intended Audience :: Education",
          "Intended Audience :: Science/Research",
          "Natural Language :: English"
      ],
      keywords='Domain shift, KPIs, Adaptation time, RL',
      author='Milad Leyli-abadi',
      author_email='milad.leyli-abadi@irt-systemx.fr',
      url="https://github.com/AI4REALNET/T4.2_Domain_Shift_KPIs.git",
      license='MPL',
      # old/ (former package domain_shift_kpis_bkp and its scripts) is not installed
      packages=setuptools.find_packages(exclude=["domain_shift_kpis_bkp", "domain_shift_kpis_bkp.*"]),
      include_package_data=True,
      package_data={
            # If any package contains *.txt or *.rst files, include them:
            "": ["*.ini"],
            # starterkit scenario, stations and checkpoint of the railway domain
            "domain_shift_kpis.domains.railway": ["assets/ecml2026/*"],
            # discrete action spaces of the power grid domain
            "domain_shift_kpis.domains.power_grid": ["assets/*.npz"],
            },
    #   data_files=get_data_files("configurations"),#[("configurations/powergrid/benchmarks/", ["configurations/powergrid/benchmarks/l2rpn_case14_sandbox.ini"])],
      install_requires=pkgs["required"],
      extras_require=pkgs["extras"],
      zip_safe=False,
      entry_points={
          'console_scripts': []
     }
)