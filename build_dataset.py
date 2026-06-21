"""
Builds a balanced training dataset for ReviewPulse's sentiment model.

Combines:
  1. The original Puma/Amazon shoe reviews (sentiments.csv) the user provided.
  2. A larger, hand-curated set of product/service reviews spanning many
     domains (electronics, food delivery, apparel, hotels, apps, etc.) with
     balanced positive / neutral / negative labels, so the classifier
     generalizes beyond shoe reviews and isn't skewed ~96% positive.

Label scheme: 0 = negative, 1 = positive, 2 = neutral  (matches the
original model's classes_ = [0, 1, 2] so behaviour stays consistent).
"""
import pandas as pd
import re

# ---- 1. Load and clean the user's original labeled data -------------------
orig = pd.read_csv('/mnt/user-data/uploads/sentiments.csv')
orig = orig[['Review Body', 'sentiments']].dropna()
orig.columns = ['text', 'label']
orig['label'] = orig['label'].astype(int)

# ---- 2. Curated balanced supplementary corpus ------------------------------
positive = [
    "Absolutely love this product, exceeded all my expectations",
    "Great quality and fast delivery, will definitely buy again",
    "Excellent customer service, they resolved my issue immediately",
    "This is amazing, best purchase I have made this year",
    "Super comfortable and looks exactly like the pictures",
    "Five stars, perfect fit and great material quality",
    "I am extremely satisfied with this purchase",
    "Wonderful experience from start to finish, highly recommend",
    "The build quality is outstanding for this price range",
    "Works perfectly, exactly what I needed",
    "Fantastic value for money, very happy with my decision",
    "The packaging was great and the product arrived undamaged",
    "Really impressed with the performance and battery life",
    "Beautiful design, sturdy and well made",
    "Customer support was friendly and quick to help",
    "Best app I have used for tracking my expenses",
    "The food was delicious and arrived hot and fresh",
    "Loved the ambience and the staff was very polite",
    "Smooth checkout process and quick shipping",
    "This exceeded my expectations, totally worth the price",
    "Highly recommend this to anyone looking for quality",
    "The fabric is soft and the stitching is neat",
    "Great battery backup and the screen is crystal clear",
    "Easy to set up and works flawlessly every time",
    "The hotel room was clean and the view was stunning",
    "Quick response from support team, problem solved in minutes",
    "Very durable and looks brand new after months of use",
    "Perfect gift, my friend absolutely loved it",
    "The app interface is intuitive and easy to navigate",
    "Comfortable fit, true to size and great cushioning",
    "Outstanding service, the technician was professional and on time",
    "I am thrilled with how well this works",
    "Top notch quality, will be ordering more soon",
    "The delivery was earlier than expected and well packaged",
    "Superb sound quality and noise cancellation works great",
    "Very happy with the color and the texture of the material",
    "This laptop handles everything smoothly without any lag",
    "Customer experience was seamless and hassle free",
    "Great value, performs better than products twice the price",
    "The staff went above and beyond to help me",
]

negative = [
    "Terrible quality, fell apart after just one use",
    "Worst purchase I have ever made, complete waste of money",
    "The product arrived damaged and customer service was unhelpful",
    "Very disappointed, nothing like the pictures shown online",
    "Poor stitching and the material feels cheap",
    "It stopped working within a week, total waste of money",
    "Extremely uncomfortable and runs way smaller than expected",
    "Horrible experience, would not recommend to anyone",
    "The delivery was delayed by two weeks with no updates",
    "Customer support never responded to my complaints",
    "Battery drains within an hour, very disappointing performance",
    "The food was cold and tasted stale, never ordering again",
    "Packaging was crushed and the item inside was broken",
    "This app keeps crashing every time I open it",
    "Rude staff and the room was dirty when we checked in",
    "Completely defective unit, had to return it immediately",
    "The size chart is misleading, this does not fit at all",
    "Cheap plastic build, broke within days of normal use",
    "I regret buying this, total waste of my hard earned money",
    "The screen has dead pixels right out of the box",
    "Refund process was a nightmare and took over a month",
    "Awful quality control, received a used and dirty item",
    "The fabric started tearing after the first wash",
    "Slow and laggy, freezes constantly during use",
    "Worst customer service experience, they were dismissive and rude",
    "Item never arrived and tracking shows no movement",
    "Smells strongly of chemicals and gave me a headache",
    "The seams ripped within a week of light use",
    "Misleading advertisement, the actual product is far inferior",
    "Highly disappointed, would not buy from this brand again",
    "Do not buy this, it is a complete scam and total garbage",
    "The sole came off within two days, very poor quality control",
    "Color faded after the first wash, looks nothing like advertised",
    "Zipper broke on the very first use, extremely flimsy",
    "I want a refund, this product is useless and badly made",
    "The strap snapped while wearing it, dangerous and poorly built",
    "Stains appeared after one wear, fabric quality is terrible",
    "Arrived with a foul smell and visible scratches",
    "Customer care kept transferring my call, never solved anything",
    "The shoes hurt my feet within minutes, very poor design",
    "Completely different size than ordered, sizing is a joke",
    "This is overpriced junk, save your money and look elsewhere",
    "The charger melted after one charge, unsafe and badly engineered",
    "Stitching unraveled within a week, clearly low quality materials",
    "I am furious, the seller sent me a counterfeit product",
    "Box was empty when it arrived, terrible fulfillment service",
    "The app logs me out constantly, completely unusable now",
    "Cushioning wore down after just two weeks of light walking",
    "Returned it immediately, quality was far below what was promised",
    "Never received a response after three emails to support",
]

neutral = [
    "The product is okay, does the job but nothing special",
    "Average quality, similar to other options at this price",
    "It works fine, though delivery took a bit longer than expected",
    "Decent product overall, a few minor issues but acceptable",
    "Not bad, not great either, exactly what I expected",
    "The material is fine, fit is reasonable for the price",
    "It's an average experience, neither impressed nor disappointed",
    "Standard quality, would consider buying again if on sale",
    "The app works as described, some features could be better",
    "Packaging was simple, product matched the description",
    "Service was acceptable, response time could be improved",
    "The food was okay, nothing memorable but filling",
    "Fits as expected, color is slightly different from the photos",
    "It's a fairly standard product, does what it says",
    "Average battery life, comparable to similar devices",
    "The room was clean but quite small for the price",
    "Reasonable quality for a budget option",
    "Works as intended, no major complaints or praises",
    "The size runs true, material feels mid-range",
    "Shipping was on time, product is satisfactory overall",
    "It's a fine product for casual use, nothing extraordinary",
    "Met my basic expectations, comfortable enough for daily wear",
    "The quality is mid range, you get what you pay for",
    "Some good points, some bad, overall a balanced experience",
    "Functions as advertised but the design feels a bit dated",
    "Adequate for occasional use, wouldn't recommend for heavy duty",
    "Neither impressed nor unimpressed, it simply works",
    "Reasonable purchase, though I expected slightly better finishing",
    "It does the basic job without any extra frills",
    "Service was prompt but the staff seemed indifferent",
    "The product matches the listing, no surprises either way",
    "Comfortable enough, though the color looks slightly duller in person",
    "Good for the price point, wouldn't expect premium quality",
    "It's fine for light use, not built for heavy duty tasks",
]

rows = []
for t in positive:
    rows.append((t, 1))
for t in negative:
    rows.append((t, 0))
for t in neutral:
    rows.append((t, 2))

curated = pd.DataFrame(rows, columns=['text', 'label'])

# ---- 3. Combine, dedupe, shuffle -------------------------------------------
combined = pd.concat([orig, curated], ignore_index=True)
combined['text'] = combined['text'].astype(str).str.strip()
combined = combined[combined['text'].str.len() > 2]
combined = combined.drop_duplicates(subset='text').sample(frac=1, random_state=42).reset_index(drop=True)

print(combined['label'].value_counts())
combined.to_csv('/home/claude/reviewpulse/training_data.csv', index=False)
print(f"Saved {len(combined)} rows to training_data.csv")
