# Data

The dataset file is not stored in this repository.

## How to get it

1. Open the [E-Commerce Shipping Data](https://www.kaggle.com/datasets/prachi13/customer-analytics) page on Kaggle.
2. Download the file `Train.csv`.
3. Save it here as `data/Train.csv`.

Please check the dataset license on the Kaggle page before reusing or sharing it.

## Columns

| Column | Description |
| --- | --- |
| `ID` | Row number |
| `Warehouse_block` | Warehouse block (A to F) |
| `Mode_of_Shipment` | Ship, Flight or Road |
| `Customer_care_calls` | Number of calls made about the shipment |
| `Customer_rating` | Customer rating from 1 to 5 |
| `Cost_of_the_Product` | Product cost |
| `Prior_purchases` | Number of earlier purchases by the customer |
| `Product_importance` | Low, medium or high |
| `Gender` | Customer gender |
| `Discount_offered` | Discount given on the product |
| `Weight_in_gms` | Product weight in grams |
| `Reached.on.Time_Y.N` | **Target.** 1 = shipment was late, 0 = arrived on time |

The dataset has 10,999 rows. About 60% of the shipments are late.
