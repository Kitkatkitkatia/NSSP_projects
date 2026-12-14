import matplotlib.pyplot as plt
import numpy as np


###################### Plotting #############################

def plot_emg(emg, fs, title):
    n_channels = emg.shape[1]

    #Time vector for plotting : create evenly spaced time bins from 0 to the total duration of the signal in s
    time_steps = np.arange(0,emg.shape[0]/fs, 1/fs)

    fig, ax = plt.subplots(n_channels, 1, constrained_layout=True, figsize=(15, 15))
    for channel_idx in range(n_channels):
        ax[channel_idx].plot(time_steps, emg[:, channel_idx])
        ax[channel_idx].set_ylabel(f"channel {channel_idx}")
    fig.supylabel("EMG Signal [uV]")
    fig.supxlabel("Time [s]")
    fig.suptitle(f"EMG Signals for the {n_channels} channels of subject 1 of the NinaPro Dataset 8 {title}")

def plot_psd(freqs_pre, Pxx_pre, freqs_post, Pxx_post):

    fig, ax = plt.subplots(1, 2, constrained_layout=True, figsize=(10, 3))
    ax[0].plot(freqs_pre, Pxx_pre, label="raw")
    ax[0].plot(freqs_post, Pxx_post, linestyle="--", label="filtered")
    ax[0].legend()
    ax[0].set_xlabel("Frequency [Hz]")
    ax[0].set_ylabel("Power Spectral Density (W/Hz)")
    ax[0].set_title("Power Spectral Density plot")

    ax[1].semilogy(freqs_pre, Pxx_pre, label="raw")
    ax[1].semilogy(freqs_post, Pxx_post, linestyle="--", label="filtered")
    ax[1].legend()
    ax[1].set_xlabel("Frequency [Hz]")
    ax[1].set_ylabel("Power Spectral Density (W/Hz)")
    ax[1].set_title("Power Spectral Density plot in Log scale")

def plot_correlation(Xtr):
    # Correlation between features (columns)
    names = ["MAV", "STD", "MAX", "MIN", "WL"]
    C = np.corrcoef(Xtr, rowvar=False)
    n_ch = 16

    fig, ax = plt.subplots(1,2,figsize=(12, 6))
    im = ax[0].imshow(C, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax[0], label="Pearson correlation", shrink=0.8)
    ax[0].grid(False)

    for k in range(1, len(names)):            
        ax[0].axhline(k * n_ch - 0.5, color="black", lw=1)
        ax[0].axvline(k * n_ch - 0.5, color="black", lw=1)

    ax[0].set_xticks([7.5, 23.5, 39.5, 55.5, 71.5], ["MAV", "STD", "MAX", "MIN", "WL"])
    ax[0].set_yticks([7.5, 23.5, 39.5, 55.5, 71.5], ["MAV", "STD", "MAX", "MIN", "WL"])
    ax[0].set_title("16 channels per feature")

    n_feat = len(names)
    X = Xtr.reshape(len(Xtr), n_feat, n_ch)

    C = C = np.mean([np.corrcoef(X[:, :, ch], rowvar=False)
             for ch in range(n_ch)], axis=0)

    im = ax[1].imshow(C, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax[1], label="Pearson correlation", shrink=0.8)
    ax[1].grid(False)

    ax[1].set_xticks(range(n_feat), names)
    ax[1].set_yticks(range(n_feat), names)
    for i in range(n_feat):
        for j in range(n_feat):
            ax[1].text(j, i, f"{C[i, j]:.3f}", ha="center", va="center")
    ax[1].set_title("mean over channels")

    fig.suptitle("Feature correlation")
    plt.tight_layout()
    plt.show()

labels = ["3: Thumb", "6: Index", "8: Middle", "11: Ring", "14: Little"]

def plot_pred_vs_true(y_val, y_preds, idx_joint_angles, title):

    fig, axes = plt.subplots(5, 1, figsize=(10,9))
    for i, joint in enumerate(idx_joint_angles):
        ax = axes[i]
        ax.plot(y_val[:,joint], label="True")
        ax.plot(y_preds[i][:], linestyle="--", label="Predicted")
        ax.legend()
        ax.set_title(f'Joint angles {labels[i]}')

    fig.suptitle(f'Prediction against ground truth {title}')
    fig.supxlabel("Time [s]")
    fig.supylabel("Angle")
    fig.tight_layout()

def plot_metric(rmse, r2, fmt, ylim=None):

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    bars = ax[0].bar(labels, rmse)
    ax[0].bar_label(bars, fmt=fmt, padding=2)

    mean = np.mean(rmse)
    ax[0].axhline(mean, color="black", ls="--", lw=1, label=f"Mean = {mean:.2f}")
    ax[0].set_ylabel("rMSE (degrees)")
    ax[0].set_title("rMSE per joint")
    ax[0].set_ylim(*(ylim or (0, max(rmse) * 1.2)))
    ax[0].legend(loc="upper left")

    bars = ax[1].bar(labels, r2)
    ax[1].bar_label(bars, fmt=fmt, padding=2)

    mean = np.mean(r2)
    ax[1].axhline(mean, color="black", ls="--", lw=1, label=f"Mean = {mean:.2f}")
    ax[1].set_ylabel("R2")
    ax[1].set_title("R2 per joint")
    ax[1].set_ylim(*(ylim or (0, max(r2) * 1.2)))
    ax[1].legend(loc="upper left")

    fig.supxlabel("Joint number and finger")
    plt.tight_layout()
    plt.show()

def plot_joint_movement(y_test, y_test_preds, repetition, stimulus, width, step, test_reps):
    r = np.asarray(repetition).reshape(-1)
    edges = np.r_[0, np.flatnonzero(r[1:] != r[:-1]) + 1, len(r)]

    # same window positions as the test set, keeping the label at each window's end
    mov = np.array([stimulus[s + width - 1]
                    for start, stop in zip(edges[:-1], edges[1:])
                    if r[start] in test_reps
                    for s in range(start, stop - width + 1, step)])

    COLS = [2, 5, 7, 10, 13]

    mov = np.asarray(mov).reshape(-1)        
    y_true = y_test[:, COLS] if y_test.shape[1] == 18 else y_test
    pred = np.column_stack(y_test_preds)

    err = np.array([np.sqrt(((y_true[mov == m] - pred[mov == m])**2).mean(axis=0)) for m in range(10)]) 

    names = ["Rest", "Thumb flex", "Thumb abd", "Index flex", "Middle flex", "Ring+little flex", "Index pointer", "Cylindrical", "Lateral", "Tripod"]
    joints = ["Thumb", "Index", "Middle", "Ring", "Little"]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(err.T) 
    fig.colorbar(im, ax=ax, label="RMSE", shrink=0.8)

    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(joints)), joints)
    ax.set_xlabel("Movement")
    ax.set_ylabel("Finger")
    ax.set_title("Test RMSE per joint and movement task")
    ax.grid(False, which="both")