# Mathematical Theory: HGV Trajectory & PINN

This document outlines the flight dynamics, atmospheric models, thermodynamic heating, and physics-informed neural network (PINN) differential residuals used in this package.

---

## 1. Flight Dynamics (3-DOF Skip-Glide Entry)

The motion of a hypersonic glide vehicle (HGV) in a vertical plane over a spherical, rotating Earth is modelled by the following 3-Degrees-of-Freedom (3-DOF) entry equations of motion:

$$\frac{dv}{dt} = -\frac{D}{m} - g(h) \sin\gamma$$

$$\frac{d\gamma}{dt} = \frac{L}{m v} - \frac{g(h) \cos\gamma}{v} + \frac{v \cos\gamma}{R_e + h}$$

$$\frac{dh}{dt} = v \sin\gamma$$

$$\frac{dr}{dt} = \frac{v \cos\gamma \cdot R_e}{R_e + h}$$

Where:
* $h$ is altitude, $v$ is velocity, $\gamma$ is flight path angle, and $r$ is downrange distance.
* $m$ is vehicle mass, $A_{\text{ref}}$ is reference area, and $R_e$ is Earth's radius.
* $g(h) = g_0 \left(\frac{R_e}{R_e+h}\right)^2$ is local gravity.
* $D = \frac{1}{2}\rho v^2 C_D A_{\text{ref}}$ and $L = \frac{1}{2}\rho v^2 C_L A_{\text{ref}}$ are drag and lift forces, with $\rho$ being air density.

---

## 2. Atmospheric & Heating Models

### 2.1 US Standard Atmosphere 1976 (USSA76)
Air density $\rho(h)$ is evaluated from hydrostatic equilibrium and the ideal gas law:

$$P(h) = P_b \left(1 + \frac{L_b(h-h_b)}{T_b}\right)^{-\frac{g_0 M_0}{R L_b}} \quad (L_b \neq 0)$$

$$P(h) = P_b \exp\left(-\frac{g_0 M_0(h-h_b)}{R T_b}\right) \quad (L_b = 0)$$

$$\rho(h) = \frac{P(h) M_0}{R T(h)}$$

Where $L_b$ is the temperature lapse rate, $M_0$ is the mean molar mass of air, and $R$ is the universal gas constant.

### 2.2 Aerodynamic Stagnation Heating
The stagnation point convective heat flux is computed using the Detra-Kemp-Riddell (DKR) approximation for blunt noses:

$$q_{\text{heat}} = C \cdot \sqrt{\frac{\rho}{R_n}} \cdot v^{3.05}$$

Where $C = 1.83 \times 10^{-4}$ is the DKR coefficient and $R_n$ is the nose radius of the HGV.

---

## 3. Physics-Informed Neural Network (PINN) Residuals

The PINN integrates physical laws directly into the neural network's loss function. The primary physical constraint used to guide the training of trajectory/atmospheric estimators is the hydrostatic pressure gradient relation:

$$\frac{d\rho}{dh} = -\frac{\rho \cdot M_0 \cdot g(h)}{R \cdot T(h)}$$

We define the physical residual $R_{\text{physics}}$ as:

$$R_{\text{physics}} = \frac{d\rho}{dh}_{\text{numerical}} - \left( -\frac{\rho \cdot M_0 \cdot g(h)}{R \cdot T(h)} \right)$$

During network training, the total loss function includes a data fitting term and a physical constraint regularization term:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \lambda \cdot ||R_{\text{physics}}||^2$$
