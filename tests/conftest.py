import os

# The whole point of this system is offline operation. Albumentations makes a
# background HTTP call to check for new versions unless told not to; setting
# this here both silences test noise and documents/enforces the offline
# requirement at the point tests run.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
