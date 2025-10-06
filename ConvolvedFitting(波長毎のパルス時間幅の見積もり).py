import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from copy import copy
import math
import numpy as np
from scipy import special
from scipy.optimize import curve_fit
import matplotlib.font_manager as fm

mpl.rcParams['pdf.fonttype'] = 42
plt.rcParams['font.family'] = "Arial"
plt.rcParams['savefig.transparent'] = True
plt.rcParams.update({'font.size': 12})
cm1 = 1/2.54 
plt.rcParams["figure.figsize"] = [8.5*cm1, 6.375*cm1]
plt.rcParams['lines.linewidth'] = 1.2
plt.rcParams['lines.markersize'] = 4

jp_font = fm.FontProperties(fname="C:\\Windows\\Fonts\\msgothic.ttc")
jp_font_large = fm.FontProperties(fname="C:\\Windows\\Fonts\\msgothic.ttc", size=25)


#####################定数設定#####################
bgsub = 10
chirpcorr = 1
centernm = 500
polynum = 6
timeorigin = -0.013035235807795805
polycoef =[ 0.01285552,0.40102555,-0.50352384,0.26291695,-0.06313935,0.0057279 ]


wavelength_range = [600, 700]

normtrace = 0
normspec = 0

time_ranges = np.array([-1,10])
baseline = -0.1

##convolvedFitを行う波長領域を指定
calucurate_wavelength=list(range(500, 600, 10))

data_path = r"C:\Users\ryota2002\Documents\研究室\Data\20251002\test\20251002_tips_test.csv"

output_folder_path=r"C:\Users\ryota2002\Documents\asciiファイルの出力場所\TEST"
#################################################


####################関数定義######################
def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx
def sinexp_conv(x, A1, r1, width, center):
        return exp_conv(x, [(A1, r1)], width, center)
    
def dblexp_conv(x, A1, r1, A2, r2, width, center):
    return exp_conv(x, [(A1, r1), (A2, r2)], width, center)

def triexp_conv(x, A1, r1, A2, r2, A3, r3, width, center):
    return exp_conv(x, [(A1, r1), (A2, r2), (A3, r3)], width, center)

def quadexp_conv(x, A1, r1, A2, r2, A3, r3, A4, r4, width, center):
    return exp_conv(x, [(A1, r1), (A2, r2), (A3, r3), (A4, r4)], width, center)

def exp_conv(x, params, width, center):
    y_all = np.zeros_like(x)
    for A, r in params:
        SQRT2 = np.sqrt(2)   
        alpha = (r * width) / SQRT2
        beta = (x - center) / (width * SQRT2)
        thresh = beta - alpha

        y = np.empty_like(x)
        mask = thresh < -1
        y[mask] = A * 0.5 * special.erfcx(-thresh[mask]) * np.exp(-beta[mask] ** 2)
        mask = ~mask
        y[mask] = A * 0.5 * (1 + special.erf(thresh[mask])) * np.exp(alpha * (alpha - 2 * beta[mask]))

        y_all += y

    return y_all
##############################################

##########データ読み込みとチャープ補正・規格化###########
pp_load_data = np.genfromtxt(data_path, delimiter = ",")
pp_wavelength = pp_load_data[0, 2:]
pp_time = pp_load_data[1:, 1]
pp_raw_data = pp_load_data[1:, 2:]
pp_data = np.copy(pp_raw_data)
pp_data_raw = np.copy(pp_data)

if bgsub != 0:
    pp_background = np.mean(pp_data[1:bgsub,:], axis = 0)
    
else:
    pp_background = np.zeros([pp_data.shape[0], pp_data.shape[1]])

pp_data_raw = pp_data - pp_background
pp_data = pp_data - pp_background
pp_data_raw[0, :] = pp_data_raw[1, :]
pp_data[0, :] = pp_data[1, :]


if chirpcorr == 1:
    pp_data_cc = np.copy(pp_data)
    for i in range(pp_data.shape[1]):
        pp_time_sub = timeorigin
        for j in range(polynum):
            pp_time_sub = pp_time_sub + polycoef[j]*((pp_wavelength[i] - centernm)/100)**(j+1)
        
        pp_time_cc = pp_time - pp_time_sub
        pp_data[:, i] = np.interp(pp_time, pp_time_cc, pp_data_raw[:,i])
pp_time_cc = pp_time


normspec = 0
wminpix = find_nearest(pp_wavelength, wavelength_range[0])
wmaxpix = find_nearest(pp_wavelength, wavelength_range[1])


baseline_pix = find_nearest(pp_time, baseline)
if wminpix > wmaxpix:
    wminpix = find_nearest(pp_wavelength, wavelength_range[1])
    wmaxpix = find_nearest(pp_wavelength, wavelength_range[0])

##############################################


########各波長に対してconvlvefitを行う######################
fig, ax = plt.subplots(dpi=400)
#パルスの各波長に対する時間幅評価を保持する配列
fitted_wavelength=[]
fitted_result_timeWidth=[]
chi2_values=[]


for i in range(len(calucurate_wavelength)):
    fig, ax = plt.subplots(dpi=600)
    
    calucurate_wavelength[i] = find_nearest(pp_wavelength, calucurate_wavelength[i])
    fitted_wavelength.append(pp_wavelength[calucurate_wavelength[i]])
    time_range = time_ranges[:]  
    disname = str(round(pp_wavelength[calucurate_wavelength[i]])) + " nm"
    
    if  normtrace == 1:
        #curveFitを行う
        popt, pcov = curve_fit(sinexp_conv, pp_time, pp_data[:, calucurate_wavelength[i]]/(np.max(pp_data[:, calucurate_wavelength[i]])))
        
        #fitting結果と元の生データをグラフで表示
        ax.plot(pp_time, pp_data[:, calucurate_wavelength[i]]/(np.max(pp_data[:, calucurate_wavelength[i]])), label = disname)
        ax.plot(pp_time,sinexp_conv(pp_time,popt[0],popt[1],popt[2],popt[3]))
        title=f"{str(round(pp_wavelength[calucurate_wavelength[i]]))}"+"nmにおける"+"吸光度の時間発展"
        ax.set_title(title, fontproperties=jp_font)
        ax.ylabel("Absorbance / a.u.")
        ax.xlabel("Delay Time / ps")
        fig.savefig(output_folder_path+f'convolved_fitting_{round(pp_wavelength[calucurate_wavelength[i]])}nm')
        
        FWHM_const=2*math.sqrt(2*math.log(2))
        print(f"{ pp_wavelength[calucurate_wavelength[i]]}"+"nmにおけるパルス時間幅(FWHM)"+f"{popt[2]*FWHM_const}+"+"ps")
        
        #データのχ2乗値を計算
        yfit = sinexp_conv(pp_time, *popt)
        chi2 = np.sum((pp_data[:, calucurate_wavelength[i]]/(np.max(pp_data[:, calucurate_wavelength[i]])) - yfit) ** 2)
        chi2_values.append(chi2)
        fitted_result_timeWidth.append(popt[2]*FWHM_const)
        
        
    elif normtrace == -1:
        popt, pcov = curve_fit(sinexp_conv,pp_time, -pp_data[:, calucurate_wavelength[i]]/(np.min(pp_data[:, calucurate_wavelength[i]]))) 
        ax.plot(pp_time, -pp_data[:, calucurate_wavelength[i]]/(np.min(pp_data[:, calucurate_wavelength[i]])), label = disname)
        ax.plot(pp_time,sinexp_conv(pp_time,popt[0],popt[1],popt[2],popt[3]))
        
        FWHM_const=2*math.sqrt(2*math.log(2))
        print(f"{ pp_wavelength[calucurate_wavelength[i]]}"+"nmにおけるパルス時間幅(FWHM)"+f"{popt[2]*FWHM_const}+"+"ps")
        
        fitted_result_timeWidth.append(popt[2]*FWHM_const)
        title=f"{str(round(pp_wavelength[calucurate_wavelength[i]]))}"+"nmにおける"+"吸光度の時間発展"
        ax.set_title(title, fontproperties=jp_font)
        ax.ylabel("Absorbance / a.u.")
        ax.xlabel("Delay Time / ps")
        fig.savefig(output_folder_path+f'convolved_fitting_{round(pp_wavelength[calucurate_wavelength[i]])}nm')
        
        #データのχ2乗値を計算
        yfit = sinexp_conv(pp_time, *popt)
        chi2 = np.sum((pp_data[:, calucurate_wavelength[i]]/(np.max(pp_data[:, calucurate_wavelength[i]])) - yfit) ** 2)
        chi2_values.append(chi2)
        
    else:
        popt, pcov = curve_fit(sinexp_conv,pp_time, pp_data[:, calucurate_wavelength[i]]*1000) 
        ax.plot(pp_time, pp_data[:, calucurate_wavelength[i]]*1000, label = disname)
        ax.plot(pp_time,sinexp_conv(pp_time,popt[0],popt[1],popt[2],popt[3]))
        
        FWHM_const=2*math.sqrt(2*math.log(2))
        print(f"{ pp_wavelength[calucurate_wavelength[i]]}"+"nmにおけるパルス時間幅(FWHM)"+f"{popt[2]*FWHM_const}+"+"ps")
        fitted_result_timeWidth.append(popt[2]*FWHM_const)
        title=f"{str(round(pp_wavelength[calucurate_wavelength[i]]))}"+"nmにおける"+"吸光度の時間発展"
        ax.set_title(title, fontproperties=jp_font)
        ax.set_ylabel("Absorbance / a.u.")
        ax.set_xlabel("Delay Time / ps")
        fig.savefig(output_folder_path+f'convolved_fitting_{round(pp_wavelength[calucurate_wavelength[i]])}nm')
        
        #データのχ2乗値を計算
        yfit = sinexp_conv(pp_time, *popt)
        chi2 = np.sum((pp_data[:, calucurate_wavelength[i]]/(np.max(pp_data[:, calucurate_wavelength[i]])) - yfit) ** 2)
        chi2_values.append(chi2)
        
fig, ax = plt.subplots(dpi=600)
ax.plot(fitted_wavelength,fitted_result_timeWidth)
ax.set_xlabel("Wavelength / nm")
ax.set_ylabel("Pulse time-width / ps")
ax.set_title("各波長でのパルス時間幅", fontproperties=jp_font)
fig.savefig(output_folder_path+'convolved_fitting_timeWidth_for_each_wavelength')

fig, ax = plt.subplots(dpi=600)
ax.plot(fitted_wavelength,chi2_values)
ax.set_title("Fittingの有用性評価", fontproperties=jp_font)
ax.set_ylabel("kai2/ nm^2")
ax.set_xlabel("Wavelength / nm",fontproperties=jp_font)
fig.savefig(output_folder_path+'convolved_fitting_kai2')