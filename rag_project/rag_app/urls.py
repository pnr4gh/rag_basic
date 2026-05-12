from django.urls import path
from .views import upload_view, ask_view

urlpatterns = [
    path("", upload_view, name="upload"),
    path("ask/", ask_view, name="ask"),
]