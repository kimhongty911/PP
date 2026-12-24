# Demo photos

`photos/` holds the photos of the eight demos and some more to try. `saved_results/` holds pictures and the text of a run that
was right: use them when the laptop does not work on the day of the presentation.

**In the web app** (best for a demo): type `npm start` in the folder `webapp/`, then use the page “Demo” or “Use your own photo”.

**In the terminal**, one photo or one text, in the folder `code/`:

```bash
python find_car_part.py ../demo/photos/1_battery.jpg          # a clean photo: battery
python find_car_part.py ../demo/photos/2_oil_filter_label.jpg # a photo with a label: part number PH4967
python find_car_part.py ../demo/photos/3_whole_car.jpg        # a whole car: YOLOv8 cuts out the headlight
python find_car_part.py --text "front brake pads"             # words
```

The picture of the result is saved in `outputs/find_car_part/result.png`.

Put your own photos (jpg, png or webp) into `photos/`. They are not shared on GitHub; only this README is.
