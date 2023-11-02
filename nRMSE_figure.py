#-------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------
# create nice boxplot for figure 3
#-------------------------------------------------------------------------------------

# imports
import os.path
from os import makedirs

import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.pyplot import text
# plt.rcParams["font.family"] = "Calibri"

#-------------------------------------------------------------------------------------
# plot settings:
SMALL_SIZE = 8
MEDIUM_SIZE = 10
BIGGER_SIZE = 12

matplotlib.rc('font', size=MEDIUM_SIZE)          # controls default text sizes
matplotlib.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
matplotlib.rc('axes', labelsize=BIGGER_SIZE)    # fontsize of the x and y labels
matplotlib.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
matplotlib.rc('ytick', labelsize=9)    # fontsize of the tick labels
matplotlib.rc('legend', fontsize=MEDIUM_SIZE)    # legend fontsize
matplotlib.rc('figure', titlesize=BIGGER_SIZE)
matplotlib.rc('legend', markerscale=MEDIUM_SIZE)

# colors = ['darkred', 'indianred', 'salmon', 'goldenrod', 'y', 'lightgreen', 'mediumaquamarine', 'lightsteelblue', 'steelblue', 'midnightblue', 'indigo']
# colors2 = ['lightgreen', 'mediumaquamarine', 'skyblue', 'steelblue', 'mediumblue' ,'midnightblue', 'indigo']
# colors = ['darkred', 'indianred', 'salmon', 'tan', 'darkkhaki', 'lightgreen', 'mediumaquamarine', 'c', 'lightsteelblue', 'steelblue', 'midnightblue']
# colors2 = ['lightgreen', 'mediumaquamarine', 'c', 'cadetblue', 'steelblue', 'slateblue', 'blue', 'darkslateblue','navy', 'indigo']

#-------------------------------------------------------------------------------------

def nRMSE_comp_plot(nRMSE_path_1, nRMSE_path_2, invar_keys = ['MD','FA', 'uFA', 'C_c', 'C_MD'], out_dir = None, fig = None, ax = None, annotate = True, save=True):
    if fig is None and ax is None:
        fig = plt.figure(figsize =(7.5, 5.25))
        ax = fig.add_subplot(111)
    elif ax is None and fig is not None:
        ax = fig.add_subplot(111)
    else:
        raise Exception('Unexpected input of Matplotlib containers.')

    if invar_keys == ['MD','FA', 'uFA', 'C_c', 'C_MD']:
        ticklabels = [r'$\mathrm{MD}$',r'$\mathrm{FA}$', r'$\mathrm{\mu FA}$', r'$\mathrm{C_c}$', r'$\mathrm{C_{MD}}$']
        positions_1 = [0.5 + 2*i for i in range(len(invar_keys))]  ; positions_2 = [1.0 + pos for pos in positions_1]
    else:
        ticklabels = None
        positions_1 = None

    container_1 = sio.loadmat(nRMSE_path_1)
    container_2 = sio.loadmat(nRMSE_path_2)

    nRMSE_1 = container_1['nRMSE']
    nRMSE_2 = container_2['nRMSE']

    if np.shape(nRMSE_1)[0] == 1 and np.shape(nRMSE_2)[0] == 1:
        boxplot = False
    else:
        boxplot = True


    if boxplot:
       #---------------------------------------------------------
        # plot customization:    
        boxprops_1 = dict(linestyle='-', linewidth=1, facecolor='steelblue', edgecolor='steelblue')
        flierprops_1 = dict(marker='o', markerfacecolor='none',
                        markeredgecolor='steelblue', markersize=6) # markersize=12
        capprops_1 = dict(color='steelblue')
        whiskerpros_1 =  dict(color='steelblue')

        boxprops_2 = dict(linestyle='-', linewidth=1, facecolor='mediumaquamarine', edgecolor='mediumaquamarine')
        flierprops_2 = dict(marker='o', markerfacecolor='none',
                        markeredgecolor='mediumaquamarine', markersize=6) # markersize=12
        capprops_2 = dict(color='mediumaquamarine')
        whiskerpros_2 =  dict(color='mediumaquamarine')

        medianprops = dict(linestyle='-', linewidth=.75, color='r')
        meanpointprops = dict(marker='^', markeredgecolor='none',
                            markerfacecolor='gold', markersize=6)
        meanlineprops = dict(linestyle='-', linewidth=.75, color='gold')
        #---------------------------------------------------------
        bp_1 = ax.boxplot(nRMSE_1, positions=positions_1, patch_artist = True, showmeans=True, meanline=False, widths=0.5,\
                        boxprops=boxprops_1, flierprops=flierprops_1, medianprops=medianprops,\
                        meanprops=meanpointprops, capprops=capprops_1, whiskerprops=whiskerpros_1)
        bp_2 = ax.boxplot(nRMSE_2, positions=positions_2, patch_artist = True, showmeans=True, meanline=False, widths=0.5,\
                        boxprops=boxprops_2, flierprops=flierprops_2, medianprops=medianprops,\
                        meanprops=meanpointprops, capprops=capprops_2, whiskerprops=whiskerpros_2)
          
        ax.xaxis.set_ticks([0.5 + pos for pos in positions_1], ticklabels)
        ax.set_xlim(0,10.5)
    #---------------------------------------------------------
    # annotate median to boxplot, if desired:
        if annotate:
            caps_1 = bp_1['caps']; caps_2 = bp_2['caps']
            caps_1 = caps_1[::2]; caps_2 = caps_2[::2]
            for line_1, line_2, median_1, median_2 in zip(caps_1, caps_2, bp_1['medians'], bp_2['medians']):
                # get position data for median line
                x_med1, y_med1 = median_1.get_xydata()[1] # top of median line
                y1 = line_1.get_xydata()[0,1] # bottom of cap line
                # overlay median value
                text(x_med1, y1, '%.3f' % y_med1, fontsize = 9,
                    horizontalalignment='right', verticalalignment='top') # draw above, right
                # get position data for median line
                x_med2, y_med2 = median_2.get_xydata()[1]
                y2 = line_2.get_xydata()[0,1] # bottom of cap line
                # overlay median value
                text(x_med2, y2, '%.3f' % y_med2, fontsize = 9,
                    horizontalalignment='right', verticalalignment='top') # draw above, right            
    else:
        bar_1 = ax.bar(positions_1, nRMSE_1, color='steelblue')
        bar_2 = ax.bar(positions_2, nRMSE_2, color='mediumaquamarine')
        if annotate:
            ax.bar_label(bar_1, label_type='edge', fmt='%.3f')           
            ax.bar_label(bar_2, label_type='edge', fmt='%.3f')
    #---------------------------------------------------------
    # plot options:
    # plt.title(title_str)
    plt.ylabel('nRMSE')
    #---------------------------------------------------------
    # save figure:                   
    if save:
        if out_dir is None:
            out_dir = os.path.split(nRMSE_path_1)[0] 
            if not os.path.exists(out_dir):
                makedirs(out_dir)      
        plt.savefig(os.path.join(out_dir, 'nRMSE_comp_plot'  + '.pdf'), format='pdf', dpi=1200, bbox_inches='tight')
    return fig, ax