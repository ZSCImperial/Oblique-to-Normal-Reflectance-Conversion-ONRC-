import pandas as pd
from scipy.constants import c  
import Fresnel_Equation as fe

glass_data = (pd.read_excel("Borosilicat glass optical properties.xlsx",sheet_name="Lane",usecols=["wl", "n", "k"]).rename(columns={"wl": "wavelength_um", "n": "ref_index", "k": "ext_coeff"}))
glass_data["frequency"] = c / (glass_data["wavelength_um"] * 1e-6)
borosilicate_df = (glass_data[["frequency", "ref_index", "ext_coeff"]].sort_values("frequency").reset_index(drop=True))

tr_data = (pd.read_excel("Borosilicat glass TR Recapture.xlsx",sheet_name="Sheet1",usecols=["Frequency (THz)", "R_45 (Experimental) (%)", "R_45 (Predicted) (%)"]).rename(columns={ "Frequency (THz)": "frequency", "R_45 (Experimental) (%)": "r_45_exp", "R_45 (Predicted) (%)": "r_45_pred"}))
tr_data["frequency"] = tr_data["frequency"] * 1e12
tr_data["r_45_exp"] = tr_data["r_45_exp"] /100
tr_data["r_45_pred"] = tr_data["r_45_pred"] /100
reflectance_df = (tr_data[["frequency", "r_45_exp", "r_45_pred"]].sort_values("frequency").reset_index(drop=True))
