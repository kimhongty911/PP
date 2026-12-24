# User guide: Car Part Finder

Project: **Data Analysis and Machine Learning for Car Part Retrieval**

For customers and for the staff of the shop. You need only a phone or a computer with a browser.

- [For customers](#for-customers): find a part
- [For the staff](#for-the-staff): parts, photos, checks
- [For admins](#for-admins): accounts, backups, alerts

---

## For customers

### Find a part with a photo

1. Open the page and press **Take or choose a photo**.
2. **Start with the label.** A number on the box, on a sticker or on the metal gives the exact part.
3. Other things in the photo? Draw a **box** around the part with your finger. Without a box the system looks for a light, a
   mirror or a wheel by itself and shows you what it found.
4. Press **Find this part**.

<img src="images/home_phone.png" width="280" alt="First page on a phone">

Good photos: a lot of light, one part, the part fills the picture, hold still. Turn a little when the label shines.

### Find a part with words or a number

Type the **number** (`PH4967`, `ph-4967` and `PH 4967` are the same) or the **name** in English or French
(`brake pads`, `filtre à huile`), then press **Search**.

### What the answers mean

| The page says | It means | What to do |
|---|---|---|
| **Exact part number** | The number is in the catalogue | Compare the picture and the car, then ask for the part |
| **Did you mean this one?** | One character is different | Compare each character with the number on your part |
| **Looks like** … / **Part type** | We know the kind of part, not which one fits your car | Send a photo of the label |
| **Probably** … | We think it is this kind of part, but we are not fully sure (about 3 of 4 are right) | Compare your part with the pictures: the most similar parts come first. Or send a photo of the label |
| **No match** | We are not sure, or the shop does not have it | Follow the advice on the page, or ask the staff |

<img src="images/result_label.png" width="240" alt="Exact part number"> <img src="images/result_probably.png" width="240" alt="Probably a headlight"> <img src="images/result_none.png" width="240" alt="No match with advice">

Under each answer you see **why**: the part we found in the photo, the text we read on the label, and how similar the part
looks. Is the box around the wrong part? Search again and draw your own box. Please tell us if the
answer was right: **Yes, right** or **No, wrong**. The staff looks at every wrong answer.

<img src="images/result_found_part.png" width="280" alt="Why this answer: the headlight that was found in a photo of a car">

### Your photos

Your photo is forgotten after the search. Only when you tick “The shop may keep my photo” is it kept, without place or
camera data, and only the staff can see it.

---

## For the staff

Press **Shop staff** and sign in. After 8 hours you have to sign in again.

### Dashboard

How many searches there were, how many found an answer, what customers said, and which parts were asked for. Look at it
once a week: parts that many people ask for and that you do not have are a chance.

![Dashboard](images/dashboard.png)

### Answers to check

**To check** shows each answer that a customer called wrong, and each answer where label and photo did not agree.
Look at it, write what the problem was, and press **Done**. Often one of these helps:

| Reason | What to do |
|---|---|
| The part is not in the catalogue | Add it |
| The photo search does not know how this part looks | Add shop photos of this part type |
| People use another name for it | Tell the developer to add the name |
| The photo was bad | Nothing; the customer already got advice |

### Add or change a part

**Add a part**: number, type and name are needed. Price, stock, brand and cars are optional. Write the cars like this:
`Toyota Camry 2012-2017; Lexus ES 2013-2018`. The search finds the new part at once.

To change a part, open it in the catalogue and press **Change this part**. To take it out of the shop, press
**Hide from customers**: old searches stay readable, and you can show it again.

### Many parts at once

1. **CSV files** → choose your file → **Check the file**.
2. You see how many parts are new, how many are updated, and every line with a mistake.
3. **Save** the good lines, or correct the file and check it again. Nothing is saved before you press Save.

Needed columns: `part_number`, `category` (the part type), `name`. In Excel choose *Save as → CSV UTF-8*.

### Shop photos: make the photo search better

The photo search learned from photos of a public collection. Add your own photos when you sell a **kind of part that the
search does not know yet**, or when it often misses one. Your photos decide only when a customer's photo is very similar to
them.

1. **Shop photos** → choose the part type → choose some photos, each from another side and in other light. The more, the
   better: in our test 5 photos of each type brought a few more sure answers, 20 photos brought more.
2. **Add the photos.** They work at once.

---

## For admins

**System** shows if everything is healthy: the AI models, the speed, alerts, backups, accounts, and who changed what.

![System page](images/system.png)

- **Accounts**: add a person, give a new password, switch an account off. Give the role *staff* to most people.
- **Backups**: one is made every day. **Make a backup now** before big changes.
- **Alerts**: a message on top of every staff page tells you what is wrong. What to do is in
  [OPERATIONS.md](OPERATIONS.md), section 6.
