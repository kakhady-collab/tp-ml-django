from django.shortcuts import render
from .ml import predict_mpg


def index(request):
    prediction = None
    error = None

    if request.method == "POST":
        try:
            cylinders = float(request.POST.get("cylinders"))
            displacement = float(request.POST.get("displacement"))
            horsepower = float(request.POST.get("horsepower"))
            weight = float(request.POST.get("weight"))
            acceleration = float(request.POST.get("acceleration"))
            model_year = float(request.POST.get("model_year"))
            origin = request.POST.get("origin")

            prediction = predict_mpg(
                cylinders, displacement, horsepower, weight,
                acceleration, model_year, origin,
            )
        except (TypeError, ValueError):
            error = "Merci de saisir des valeurs numériques valides."

    return render(request, "regression/index.html", {
        "prediction": prediction,
        "error": error,
    })
