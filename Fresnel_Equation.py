import all_data as data
import numpy as np 
from scipy.interpolate import interp1d
from scipy.constants import epsilon_0, mu_0, c  
import mpmath as mp # type: ignore
mp.mp.dps = 100  # increase precision

def calculate_reflectance(angle, thickness, frequency, n1_real, n1_imag, polarization='p'):
    n_0 = 1.0
    n_1 = mp.mpc(n1_real, -n1_imag)
    theta_0 = mp.radians(angle)
    theta_1 = mp.asin(n_0 * mp.sin(theta_0) / n_1)
    lambda_0 = c / frequency
    delta = 2 * mp.pi * n_1 * thickness * mp.cos(theta_1) / lambda_0

    sqrt_em_mu = mp.sqrt(mp.mpf(epsilon_0) / mp.mpf(mu_0))
    if polarization == 'p':
        eta_0 = n_0 * sqrt_em_mu / mp.cos(theta_0)
        eta_1 = n_1 * sqrt_em_mu / mp.cos(theta_1)
    elif polarization == 's':
        eta_0 = n_0 * sqrt_em_mu * mp.cos(theta_0)
        eta_1 = n_1 * sqrt_em_mu * mp.cos(theta_1)
    else:
        raise ValueError("Polarization must be 'p' or 's'.")

    r_num = 1j * (eta_0**2 - eta_1**2) * mp.sin(delta)
    r_den = eta_1 * 2 * eta_0 * mp.cos(delta) + 1j * (eta_0**2 + eta_1**2) * mp.sin(delta)
    r = r_num / r_den
    # return r** 2
    return float(mp.fabs(r) ** 2)

def reflectance(angle=45, thickness=10e-4, index1=0, index2=850):
    # Initialize arrays to store results
    frequency_array = []
    n1_real_array = []
    n1_imag_array = []
    reflectance_p_array = []
    reflectance_s_array = []
    reflectance_unpol_array = []

    # Loop over the specified range of indices
    for order in range(index1, index2 + 1):
        # Extract frequency and refractive index values from the dataframe
        frequency = data.borosilicate_df.iat[order, 0]
        n1_real = data.borosilicate_df.iat[order, 1]
        n1_imag = data.borosilicate_df.iat[order, 2]

        # Calculate reflectance for p and s polarizations
        R_p = calculate_reflectance(angle, thickness, frequency, n1_real, n1_imag, polarization='p')
        R_s = calculate_reflectance(angle, thickness, frequency, n1_real, n1_imag, polarization='s')

        # Store results in arrays
        frequency_array.append(frequency)
        n1_real_array.append(n1_real)
        n1_imag_array.append(n1_imag)
        reflectance_p_array.append(R_p)
        reflectance_s_array.append(R_s)
        reflectance_unpol_array.append((R_p + R_s) / 2)  # Unpolarized reflectance

    # Stack results into a single numpy array
    result_array = np.column_stack((
        np.array(frequency_array),
        np.array(n1_real_array),
        np.array(n1_imag_array),
        np.array(reflectance_p_array),
        np.array(reflectance_s_array),
        np.array(reflectance_unpol_array)
    ))
    return result_array

def calculate_reflectance_derived(angle, thickness, frequency, n1_real, n1_imag, polarization='p'):
    n_1 = mp.mpc(n1_real, -n1_imag)  # Complex refractive index for medium 1
    M = mp.mpc((2 * np.pi * frequency * n_1 * thickness / c).real, (2 * np.pi * frequency * n_1 * thickness / c).imag)
    U = mp.mpc(mp.sqrt(1 - 1 / (2 * n_1**2)).real, mp.sqrt(1 - 1 / (2 * n_1**2)).imag)

    if angle == 0:
        # Normal incidence reflectance calculation
        sinM, cosM = mp.sin(M), mp.cos(M)
        numerator = -(1 - n_1**2)**2 * sinM**2
        denominator = (4 * n_1**2 * cosM**2 - (1 + n_1**2)**2 * sinM**2 + 4j * n_1 * (1 + n_1**2) * sinM * cosM)
        return float(mp.fabs(numerator / denominator))
    
    elif angle == 45 and polarization =='p':
        # p-polarized reflectance calculation at 45 degrees
        sinMU, cosMU = mp.sin(M * U), mp.cos(M * U)
        numerator = -(n_1**2 - 1)**4 * sinMU**2
        term1 = (2 * n_1**2 * (2 * n_1**2 - 1)**2 / U**2) * cosMU**2
        term2 = 1j * (2 * n_1 * mp.sqrt(2) * (2 * n_1**2 - 1) * (n_1**4 + 2 * n_1**2 - 1) / U) * sinMU * cosMU
        term3 = -(n_1**4 + 2 * n_1**2 - 1)**2 * sinMU**2
        denominator = term1 + term2 + term3
        return float(mp.fabs(numerator / denominator))
    
    elif angle == 45 and polarization =='s':
        sinMU, cosMU = mp.sin(M * U), mp.cos(M * U)
        numerator = -(1 - n_1**2)**2 * sinMU**2
        denominator = (2 * n_1**2 * U**2 * cosMU**2 - n_1**4 * sinMU**2 + 1j * 2 * mp.sqrt(2) * n_1**3 * U * sinMU * cosMU)
        return float(mp.fabs(numerator / denominator))
    
    else:
        raise ValueError("Invalid incident_angle or polarization. incident_angle must be 0 or 45, polarization must be 'p' or 's'.")

def reflectance_derived(angle=45 , thickness=10e-4, index1=0, index2=850):
    frequency_array, n1_real_array, n1_imag_array, reflectance_p_array, reflectance_s_array, reflectance_unpol_array = [], [], [], [], [], []

    for order in range(index1, index2 + 1):
        # Extract frequency and refractive index values from the dataframe
        frequency = data.borosilicate_df.iat[order, 0]
        n1_real = data.borosilicate_df.iat[order, 1]
        n1_imag = data.borosilicate_df.iat[order, 2]

        # Calculate reflectance for p and s polarizations
        R_p_derived = calculate_reflectance_derived(angle, thickness, frequency, n1_real, n1_imag, polarization='p')
        R_s_derived = calculate_reflectance_derived(angle, thickness, frequency, n1_real, n1_imag, polarization='s')

        # Store results in arrays
        frequency_array.append(frequency)
        n1_real_array.append(n1_real)
        n1_imag_array.append(n1_imag)
        reflectance_p_array.append(R_p_derived)
        reflectance_s_array.append(R_s_derived)
        reflectance_unpol_array.append((R_p_derived + R_s_derived) / 2)  # Unpolarized reflectance

    # Stack results into a single numpy array
    Result_array = np.column_stack((np.array(frequency_array), np.array(n1_real_array), np.array(n1_imag_array), np.array(reflectance_p_array), np.array(reflectance_s_array), np.array(reflectance_unpol_array)))
    return Result_array

def get_ref_index(frequency_Hz):
    frequency_array = data.borosilicate_df.iloc[:, 0].to_numpy()  # First column: frequency
    n_array = data.borosilicate_df.iloc[:, 1].to_numpy()                  # Second column: real refractive index
    n_interp = interp1d(frequency_array, n_array, kind='linear', fill_value='extrapolate')
    n_val = float(n_interp(frequency_Hz))
    return n_val

def get_ext_coefficient(frequency_Hz):
    frequency_array = data.borosilicate_df.iloc[:, 0].to_numpy()  # First column: frequency
    k_array = data.borosilicate_df.iloc[:, 2].to_numpy()                  # Third column: extinction coefficient
    k_interp = interp1d(frequency_array, k_array, kind='linear', fill_value='extrapolate')
    k_val = float(k_interp(frequency_Hz))
    return k_val

def get_s_p_ratio(frequency_Hz):
    reflectance_45 = reflectance(45)
    frequency_array = reflectance_45[:, 0]
    R_p_array = reflectance_45[:, 3]
    R_s_array = reflectance_45[:, 4]
    R_p_interp1d = interp1d(frequency_array, R_p_array, kind='linear', fill_value='extrapolate')
    R_s_interp1d = interp1d(frequency_array, R_s_array, kind='linear', fill_value='extrapolate')
    return R_s_interp1d(frequency_Hz) / R_p_interp1d(frequency_Hz)

def calculate_conversion(frequency, R_45, n_real, n_imag, polarization):
    n_1 = mp.mpc(n_real, -n_imag)  # Use mpmath for complex numbers
    U = mp.sqrt(1 - 1 / (2 * n_1**2))
    i = mp.mpc(0, 1)

    # theta_0 = mp.radians(45)
    # theta_1 = mp.asin(1 * mp.sin(theta_0) / n_1)
    # delta = 2 * mp.pi * n_1 * 10e-4 * frequency * mp.cos(theta_1) / c

    if polarization == 'p':
        bracket = -(n_1**4 + 2*n_1**2 - 1) + 1 * (n_1**2 - 1)**2 / mp.sqrt(R_45)
        # prefactor
        factor = (i * mp.sqrt(2) * U) / (2 * n_1 * (2*n_1**2 - 1))
        # full inner term for atan
        inner = 1 / (factor * bracket)
        # compute M
        phi = (1 / U) * mp.atan(inner)
    
    elif polarization == 's':
        # Pre‐factor i*√2/(2*n1*U)
        factor = i * mp.sqrt(2) / (2 * n_1 * U)
        # Inner expression: -n1^2 ± (n1^2 - 1)/√Rs
        expr = -n_1**2 + (n_1**2 - 1) / mp.sqrt(R_45)
        # Argument of arctan: 1 / (factor * expr)
        arg = 1 / (factor * expr)
        # Compute M
        phi = (1 / U) * mp.atan(arg)
        
    else:
        raise ValueError("Polarization must be 'p' or 's'")
    
    sinm, cosm = mp.sin(phi), mp.cos(phi)
    numerator = -(1 - n_1**2)**2 * sinm**2
    denominator = (4 * n_1**2 * cosm**2 - (1 + n_1**2)**2 * sinm**2 + 4 * i * n_1 * (1 + n_1**2) * sinm * cosm)
    R_0 = numerator / denominator
    return float(mp.re(R_0))

def convert(input_frequency, input_reflectance):
    #the subject of the conversion is the unpolarized reflectance at 45° incidence
    s_p_ratio = get_s_p_ratio(input_frequency)
    n_1_real = get_ref_index(input_frequency)
    n_1_imag = get_ext_coefficient(input_frequency)
    R_p_restored = 2 * input_reflectance/(s_p_ratio + 1)
    R_s_restored = R_p_restored * s_p_ratio
    converted_from_R_p = calculate_conversion(input_frequency, R_p_restored, n_1_real, n_1_imag, 'p')
    converted_from_R_s = calculate_conversion(input_frequency, R_s_restored, n_1_real, n_1_imag, 's')
    R_0_converted = (converted_from_R_p + converted_from_R_s) / 2
    return R_0_converted


def calculate_reflectance_lossless(angle, thickness, frequency, n1_real, polarization='p'):
    n_0 = mp.mpf('1.0')
    n_1 = mp.mpf(n1_real)
    theta_0 = mp.radians(angle)
    theta_1 = mp.asin(n_0 * mp.sin(theta_0) / n_1)
    lambda_0 = mp.mpf(c) / mp.mpf(frequency)
    delta = 2 * mp.pi * n_1 * thickness * mp.cos(theta_1) / lambda_0

    sqrt_em_mu = mp.sqrt(mp.mpf(epsilon_0) / mp.mpf(mu_0))
    if polarization == 'p':
        eta_0 = n_0 * sqrt_em_mu / mp.cos(theta_0)
        eta_1 = n_1 * sqrt_em_mu / mp.cos(theta_1)
    elif polarization == 's':
        eta_0 = n_0 * sqrt_em_mu * mp.cos(theta_0)
        eta_1 = n_1 * sqrt_em_mu * mp.cos(theta_1)
    else:
        raise ValueError("Polarization must be 'p' or 's'.")

    r_num = 1j * (eta_0**2 - eta_1**2) * mp.sin(delta)
    r_den = eta_1 * 2 * eta_0 * mp.cos(delta) + 1j * (eta_0**2 + eta_1**2) * mp.sin(delta)
    r = r_num / r_den

    return float(mp.fabs(r) ** 2)

def reflectance_lossless(angle=45, thickness=10e-4, index1=0, index2=850):
    frequency_array, n1_real_array, n1_imag_array = [], [], []
    reflectance_p_array, reflectance_s_array, reflectance_unpol_array = [], [], []

    for order in range(index1, index2 + 1):
        frequency = data.borosilicate_df.iat[order, 0]
        n1_real = data.borosilicate_df.iat[order, 1]
        n1_imag = data.borosilicate_df.iat[order, 2]

        R_p = calculate_reflectance_lossless(angle, thickness, frequency, n1_real, polarization='p')
        R_s = calculate_reflectance_lossless(angle, thickness, frequency, n1_real, polarization='s')

        frequency_array.append(frequency)
        n1_real_array.append(n1_real)
        n1_imag_array.append(n1_imag)
        reflectance_p_array.append(R_p)
        reflectance_s_array.append(R_s)
        reflectance_unpol_array.append((R_p + R_s) / 2)

    return np.column_stack([frequency_array, n1_real_array, n1_imag_array, reflectance_p_array, reflectance_s_array, reflectance_unpol_array])

def calculate_reflectance_fresnel(angle, thickness, frequency, n1_real, n1_imag, polarization='p'):
    n_0 = 1.0  # Refractive index of medium 0 (air)
    n_1 = mp.mpc(n1_real, n1_imag)  # Complex refractive index for medium 1
    theta_0 = mp.radians(angle)  # Incident angle in radians
    theta_1 = mp.asin(n_0 * mp.sin(theta_0) / n_1)  # Transmission angle in medium 1 (Snell's law)
    lambda_0 = c / frequency  # Wavelength in medium 0
    delta = 2 * mp.pi * n_1 * thickness * mp.cos(theta_1) / lambda_0  # Phase thickness

    # Fresnel reflection coefficients for p and s polarization
    if polarization == 'p':
        r_01 = (n_1 * mp.cos(theta_0) - n_0 * mp.cos(theta_1)) / (n_1 * mp.cos(theta_0) + n_0 * mp.cos(theta_1))
        r_10 = (n_0 * mp.cos(theta_1) - n_1 * mp.cos(theta_0)) / (n_0 * mp.cos(theta_1) + n_1 * mp.cos(theta_0))
    elif polarization == 's':
        r_01 = (n_0 * mp.cos(theta_0) - n_1 * mp.cos(theta_1)) / (n_0 * mp.cos(theta_0) + n_1 * mp.cos(theta_1))
        r_10 = (n_1 * mp.cos(theta_1) - n_0 * mp.cos(theta_0)) / (n_1 * mp.cos(theta_1) + n_0 * mp.cos(theta_0))

    # Total reflection coefficient for thin film (multiple reflections)
    r = (r_01 + r_10 * mp.exp(2j * delta)) / (1 + r_01 * r_10 * mp.exp(2j * delta))

    # Reflectance is the squared magnitude of the reflection coefficient
    R = mp.fabs(r) ** 2
    return float(R)

def reflectance_fresnel(angle=45, thickness=10e-4, index1=0, index2=850):
    # Initialize arrays to store results   
    frequency_array = []
    n1_real_array = []
    n1_imag_array = []
    reflectance_p_array = []
    reflectance_s_array = []
    reflectance_unpol_array = []

    # Loop over the specified range of indices
    for order in range(index1, index2 + 1):
        # Extract frequency and refractive index values from the dataframe
        frequency = data.borosilicate_df.iat[order, 0]
        n1_real = data.borosilicate_df.iat[order, 1]
        n1_imag = data.borosilicate_df.iat[order, 2]

        # Calculate reflectance for p and s polarizations using Fresnel equations
        R_p = calculate_reflectance_fresnel(angle, thickness, frequency, n1_real, n1_imag, polarization='p')
        R_s = calculate_reflectance_fresnel(angle, thickness, frequency, n1_real, n1_imag, polarization='s')

        # Store results in arrays
        frequency_array.append(frequency)
        n1_real_array.append(n1_real)
        n1_imag_array.append(n1_imag)
        reflectance_p_array.append(R_p)
        reflectance_s_array.append(R_s)
        reflectance_unpol_array.append((R_p + R_s) / 2)  # Unpolarized reflectance

    # Stack results into a single numpy array
    Result_array = np.column_stack((
        np.array(frequency_array),
        np.array(n1_real_array),
        np.array(n1_imag_array),
        np.array(reflectance_p_array),
        np.array(reflectance_s_array),
        np.array(reflectance_unpol_array)
    ))
    return Result_array