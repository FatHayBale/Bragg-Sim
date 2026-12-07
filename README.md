# Bragg-Sim
This Monte Carlo method based simulation tries to replicate the behaviour of charged particles and produces Bragg peaks and depth dose profiles. By default Bragg-Sim simulates a 150 MeV proton beam in water. However, all simulation parameters can be edited within `config.yaml`.

## Installation

Python 3 is required along with the python packages numpy, matplotlib and pyyaml.

```bash
pip install -r requirements.txt

```


## Usage

Using the default configuration file:

```bash
python bragg_sim.py
```

Or providing your own configuration file:

```bash
python bragg_sim.py my_config.yaml
```

## Physics Model

Particles are tracked in 2-D (z and x) using vectorised NumPy arrays. Particles have `stopping_power` determined using the Relativistic Bethe-Bloch equation, and show energy straggling simulated as a Gaussian distribution with standard deviation given by the Bohr straggling value `bohr_sigma`. They undergo Multiple Coulomb scattering, where the angular scatter is taken from Highland's equation with standard deviation `highland_sigma`. By default, a logarithmic correction is not applied to the step scattering. Particles are stepped with step length `ds`. This is constrained so that the maximum energy lost on each step is `max_energy_loss_fraction`, and steps cannot be smaller than `min_step_cm`. They may also interact (optional). There is a simple probability of interaction per cm, given by `nuclear_loss_per_cm` (default = 0.0). If interaction occurs, the particle loses all of its remaining energy at the interaction point.



### Simplifications

Unlike advanced radiation transport codes such as Geant4 and FLUKA, Bragg-Sim is a simplified transport code:

Particles are only tracked in 2-D (depth, z, and transverse, x) rather than 3-D. The Bethe-Bloch equation in Bragg-Sim does not include shell, density or Barkas corrections. Bragg-Sim does not track secondary particles such as delta rays, neutrons or nuclear fragments. Once a particle has stopped, it instantly deposits all of its remaining energy at that point.



## Configuration
All simulation settings are defined in [`config.yaml`](config.yaml) (units: MeV, cm, radians, g/cm³):

- `beam`: Initial particle energy, Gaussian energy spread, number of particles, beam spatial and angular spread, and the mass and charge of the particle. 
- `medium`: Medium density, Z/A ratio, excitation energy (I, in eV) and radiation length (X ) . 
- `transport`: Maximum and minimum step sizes. There is also a minimum energy for particles to still be transported. Options exist to enable/disable adaptive stepping, energy straggling, scattering and the Highland logarithmic correction. An optional nuclear interaction rate can also be enabled. 
- `grid`: Dimensions of the region for which data is scored (z up to `z_max_cm`, and x half-width `x_half_width_cm`). Data is binned with bin sizes `dz_cm` and `dx_cm`.
- `output`: Defines where output files are saved. It also enables or disables PNG, CSV and/or interactive outputs. Output normalisation and the colour map or log scale for the 2-D heatmap can also be configured. 
- `random_seed`: Sets the seed for the random number generator so that simulations are reproducible.

**Note** [tissue_media.yaml](tissue_media.yaml) exists to save the time from manualy looking for the properties of some human tissues.


## Outputs
Unless specified otherwise, Bragg-Sim saves data in the `output/` directory. The following files are produced:

- `bragg_peak.png`: Contains both a 1-D depth dose profile and 2-D heatmap of energy deposition. The R80 value is also shown.
- `depth_dose.csv`: A list of depths (in cm) and the corresponding dose (normalised to the maximum of peak (0-100%), or energy deposited, in MeV/cm).
- `summary.txt`: Produces text file containing information including R90, R80 and R50 values, the ratio of maximum to entrance dose, the number of steps and a verification that energy has been conserved.


Example of the output

```text
Beam energy: 150 MeV
Particles: 100000
Peak depth: 15.525 cm
Distal R90 / R80 / R50: 15.716 / 15.801 / 15.998 cm
Peak-to-entrance ratio: 5.16
Transport steps: 452
Energy escaped box: 0.0 MeV
Energy outside grid: 0.0 MeV
Energy accounted for: 100.0000%
```
<img width="2100" height="750" alt="bragg_peak" src="https://github.com/user-attachments/assets/0fb1ba66-8b85-4d53-884c-b8ad9b91d31f" />


## License
MIT
