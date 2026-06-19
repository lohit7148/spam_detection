"""
generate_dataset.py
--------------------
Creates a synthetic but realistic labeled SMS dataset (spam vs ham)
and saves it to data/spam_dataset.csv

NOTE: In a real-world project, you would normally use the public
"SMS Spam Collection" dataset (UCI Machine Learning Repository).
This generator is provided so the project runs fully offline.
To use the real dataset instead, just replace data/spam_dataset.csv
with a CSV containing two columns: label, message
"""

import random
import csv

random.seed(42)

# ---------- Building blocks for SPAM messages ----------
spam_templates = [
    "Congratulations! You have WON a {prize} worth ${amount}. Click {link} to claim now!",
    "URGENT: Your account has been suspended. Verify immediately at {link} or lose access.",
    "FREE entry to win a {prize}! Text WIN to {number} now, limited time offer!",
    "You have been selected for a guaranteed loan of ${amount}. No credit check! Apply at {link}",
    "Hot singles in your area want to chat NOW! Click {link} to meet them tonight!",
    "Claim your FREE {prize} today! Just pay shipping. Call {number} now!",
    "WINNER!! As a valued customer you have been selected to receive a ${amount} reward. Reply YES.",
    "Final notice: Your subscription will be cancelled unless you confirm payment at {link}",
    "Get rich quick! Earn ${amount} a week working from home. Sign up at {link} today!",
    "Your prize of ${amount} cash is waiting! Call {number} before it expires today.",
    "100% FREE {prize} just for you! No purchase necessary, click {link} now!",
    "Limited time: Buy 1 get 3 FREE {prize}! Offer ends today, order now at {link}",
    "Dear customer, you've won a {prize} lottery worth ${amount}. Send your details to claim.",
    "ALERT: Unusual activity detected on your bank account. Confirm identity at {link} now.",
    "Congrats! Your number was randomly selected to win ${amount}! Text CLAIM to {number}",
    "Act now! Your loan of ${amount} has been pre-approved. No fees, click {link}",
    "FREE Ringtones! Reply with your favorite artist to {number} to get yours now!",
    "Last chance to claim your {prize}! Offer expires in 24 hours, call {number}",
    "You're pre-qualified for a ${amount} cash reward. Click {link} to claim before it expires.",
    "Cheap meds online no prescription needed! Visit {link} for huge discounts today!",
]

prizes = ["iPhone 16", "vacation package", "gift card", "laptop", "smartwatch",
          "cruise trip", "PlayStation 5", "cashback voucher", "luxury watch", "shopping spree"]
links = ["bit.ly/claim-now", "win-prize.net", "secure-verify.com", "freegift.co",
         "fastcash-now.com", "click-here2win.com", "your-reward.biz"]
numbers = ["80088", "70070", "90909", "60060", "85858", "12345"]

# ---------- Building blocks for HAM (legitimate) messages ----------
ham_templates = [
    "Hey, are we still on for {event} at {time}?",
    "Can you pick up some {item} on your way home?",
    "Just landed, will call you in {duration} once I get to the hotel.",
    "Don't forget we have the {event} meeting tomorrow at {time}.",
    "Thanks for the {item} yesterday, it was really helpful!",
    "Running about {duration} late, sorry! See you soon.",
    "Happy birthday! Hope you have an amazing day :)",
    "Can you send me the notes from the {event} class?",
    "Let's grab {item} this weekend, it's been a while.",
    "Mom said dinner is at {time}, don't be late.",
    "I finished the report, sending it over in {duration}.",
    "How was your {event}? Heard it went really well.",
    "Reminder: dentist appointment is scheduled for {time} on Thursday.",
    "Can we reschedule our call to {time} tomorrow instead?",
    "I'm at the store, do you need anything besides {item}?",
    "Loved the photos from {event}! We should do that again soon.",
    "Traffic is bad, might be {duration} late to {event}.",
    "Hey, just checking in - how are you feeling today?",
    "Let me know if {time} works for the {event} catch up.",
    "Sure, I'll bring the {item} for the {event} this weekend.",
]

events = ["the game", "the project", "lunch", "the workshop", "the conference",
          "the party", "the gym session", "the trip", "movie night", "the meeting"]
items = ["milk", "groceries", "the documents", "coffee", "bread", "tickets",
         "the book", "snacks", "the charger", "pizza"]
times = ["6pm", "noon", "9am", "7:30pm", "10am", "3pm", "5pm", "8am"]
durations = ["10 minutes", "an hour", "20 minutes", "half an hour", "5 minutes"]

def fill(template):
    return template.format(
        prize=random.choice(prizes),
        amount=random.choice([500, 1000, 250, 5000, 100, 2500, 750, 10000]),
        link=random.choice(links),
        number=random.choice(numbers),
        event=random.choice(events),
        item=random.choice(items),
        time=random.choice(times),
        duration=random.choice(durations),
    )

def build_dataset(n_spam=300, n_ham=400):
    rows = []
    for _ in range(n_spam):
        msg = fill(random.choice(spam_templates))
        rows.append(("spam", msg))
    for _ in range(n_ham):
        msg = fill(random.choice(ham_templates))
        rows.append(("ham", msg))
    random.shuffle(rows)
    return rows

if __name__ == "__main__":
    rows = build_dataset()
    out_path = "data/spam_dataset.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "message"])
        writer.writerows(rows)
    print(f"Dataset created: {out_path} ({len(rows)} messages)")
