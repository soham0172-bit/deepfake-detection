# Deepfake Image Detection Platform

A production-style full-stack application that detects deepfake images using
a ResNet50 transfer-learning model, served through a Flask REST API and
consumed by a React frontend.

## Overview

This platform lets a user upload an image (drag-and-drop or file picker) and
receive a real-time classification of **Real** vs **Deepfake**, along with
confidence percentages for each class. The system is structured as two
independently deployable services — a Flask ML inference API and a React
client — connected over a documented REST contract, and is Docker-ready for
containerized deployment.