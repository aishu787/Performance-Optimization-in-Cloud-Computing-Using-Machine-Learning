import shutil
from django.shortcuts import render, redirect
from sklearn.model_selection import train_test_split
from .models import userRegisteredTable
from django.core.exceptions import ValidationError
from django.contrib import messages


def userRegisterCheck(request):
    if request.method == "POST":
        name = request.POST.get("name")
        email = request.POST.get("email")
        username = request.POST.get("loginId")
        mobile = request.POST.get("mobile")
        password = request.POST.get("password")

        user = userRegisteredTable(
            name=name,
            email=email,
            loginid=username,
            mobile=mobile,
            password=password,
        )

        try:
            user.full_clean()
            user.save()
            messages.success(request, 'registration Successfully done,please wait for admin APPROVAL')
            return render(request, "userRegisterForm.html")
        except ValidationError as ve:
            error_messages = []
            for field, errors in ve.message_dict.items():
                for error in errors:
                    error_messages.append(f"{field.capitalize()}: {error}")
            return render(request, "userRegisterForm.html", {"messages": error_messages})
        except Exception as e:
            return render(request, "userRegisterForm.html", {"messages": [str(e)]})

    return render(request, "userRegisterForm.html")


def userLoginCheck(request):
    if request.method == 'POST':
        username = request.POST['userUsername']
        password = request.POST['userPassword']

        try:
            user = userRegisteredTable.objects.get(loginid=username, password=password)
            if user.status == 'Active':
                request.session['id'] = user.id
                request.session['name'] = user.name
                request.session['email'] = user.email
                return render(request, 'users/userHome.html')
            else:
                messages.error(request, 'Status not activated please wait for admin approval')
                return render(request, 'userLoginForm.html')
        except:
            messages.error(request, 'Invalid details please enter details carefully or Please Register')
            return render(request, 'userLoginForm.html')
    return render(request, 'userLoginForm.html')


def userHome(request):
    if not request.session.get('id'):
        return render(request, 'userLoginForm.html')
    return render(request, 'users/userHome.html')


import os
import subprocess
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib


def _load_metrics():
    """Read metrics CSV and return a fully-populated dict (or None on error)."""
    csv_path = os.path.join('media', 'model_metrics.csv')
    if not os.path.exists(csv_path):
        return None

    df = pd.read_csv(csv_path)
    row = df.iloc[0]

    svm_mse  = float(row['SVM_MSE'])
    svm_r2   = float(row['SVM_R2'])
    svm_rmse = float(row.get('SVM_RMSE', svm_mse ** 0.5))
    svm_mae  = float(row.get('SVM_MAE', 0))

    dt_mse   = float(row['DT_MSE'])
    dt_r2    = float(row['DT_R2'])
    dt_rmse  = float(row.get('DT_RMSE', dt_mse ** 0.5))
    dt_mae   = float(row.get('DT_MAE', 0))

    svm_accuracy = max(0, min(100, round(svm_r2 * 100, 2)))
    dt_accuracy  = max(0, min(100, round(dt_r2  * 100, 2)))
    best_model   = "SVM" if svm_mse < dt_mse else "Decision Tree"

    return {
        'svm_mse':      round(svm_mse,  4),
        'svm_r2':       round(svm_r2,   4),
        'svm_rmse':     round(svm_rmse, 4),
        'svm_mae':      round(svm_mae,  4),
        'svm_accuracy': svm_accuracy,
        'dt_mse':       round(dt_mse,   4),
        'dt_r2':        round(dt_r2,    4),
        'dt_rmse':      round(dt_rmse,  4),
        'dt_mae':       round(dt_mae,   4),
        'dt_accuracy':  dt_accuracy,
        'best_model':   best_model,
    }


def training(request):
    if not request.session.get('id'):
        return render(request, 'userLoginForm.html')

    try:
        metrics = _load_metrics()
        if metrics is None:
            raise FileNotFoundError("model_metrics.csv not found. Please run training first.")
        return render(request, 'users/training.html', {'metrics': metrics})
    except Exception as e:
        return render(request, 'users/training.html', {'error': str(e)})


def run_training(request):
    """Trigger model re-training via the standalone script."""
    if not request.session.get('id'):
        return render(request, 'userLoginForm.html')

    if request.method == 'POST':
        try:
            script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  'train_models.py')
            result = subprocess.run(
                [sys.executable, script],
                cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                capture_output=True, text=True, timeout=300
            )
            if result.returncode != 0:
                raise RuntimeError(result.stderr or result.stdout)

            # Reload model into the global after training
            _reload_model()

            metrics = _load_metrics()
            return render(request, 'users/training.html', {
                'metrics': metrics,
                'train_success': True,
                'train_log': result.stdout,
            })
        except Exception as e:
            return render(request, 'users/training.html', {'error': f"Training failed: {str(e)}"})

    return redirect('training')


# ── Global model / scaler ─────────────────────────────────────────────────────
_model  = None
_scaler = None

def _reload_model():
    global _model, _scaler
    try:
        saved = joblib.load('media/BestModel_SVM.pkl')
        _model  = saved['model']
        _scaler = saved['scaler']
    except Exception as ex:
        _model  = None
        _scaler = None
        print(f"Model reload error: {ex}")

_reload_model()   # load on startup


def prediction(request):
    result = None
    error  = None
    results_list = []

    if request.method == 'POST':
        try:
            if _model is None or _scaler is None:
                raise ValueError("Model not loaded. Please run training first.")

            cpu     = float(request.POST.get('cpu',     0))
            memory  = float(request.POST.get('memory',  0))
            network = float(request.POST.get('network', 0))
            disk    = float(request.POST.get('disk',    0))

            new_data        = np.array([[cpu, memory, network, disk]])
            new_data_scaled = _scaler.transform(new_data)
            prediction_val  = _model.predict(new_data_scaled)
            predicted_latency = round(float(prediction_val[0]), 2)

            results_list = [{
                "CPU_Usage_percent":    cpu,
                "Memory_Usage_MB":      memory,
                "Network_Usage_MBps":   network,
                "Disk_IO_MBps":         disk,
                "Predicted_Latency_ms": predicted_latency,
            }]
            result = predicted_latency

        except ValueError as ve:
            error = f"Invalid input: {str(ve)}"
        except Exception as e:
            error = str(e)

    return render(request, 'users/prediction.html', {
        'result':       result,
        'error':        error,
        'results_list': results_list,
    })
