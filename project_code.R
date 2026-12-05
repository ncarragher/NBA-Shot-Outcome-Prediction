# NAME: Nate Carragher | NUMBER: 3440

library(readr)

# Load training data
train_df <- read_csv(
  "training.csv.gz",
  col_types = cols(
    contester4_id = col_character(),
    distcont4 = col_double()
  )
)

# Baseline
baseline_prob <- mean(train_df$outcome)

baseline_logloss <- -mean(
  train_df$outcome * log(baseline_prob) +
    (1 - train_df$outcome) * log(1 - baseline_prob)
)

baseline_logloss


table(train_df$outcome)
prop.table(table(train_df$outcome))

tapply(train_df$outcome, train_df$three, mean)

cor(train_df$distance, train_df$outcome)

table(train_df$shottype)
tapply(train_df$outcome, train_df$shottype, mean)

table(train_df$contested)
tapply(train_df$outcome, train_df$contested, mean)

table(train_df$num_contesters)
tapply(train_df$outcome, train_df$num_contesters, mean)

# Train / validation split

set.seed(123)

n <- nrow(train_df)

train_index <- sample(
  1:n,
  size = 0.80 * n
)

model_df <- train_df[train_index, ]
validation_df <- train_df[-train_index, ]


# First logistic regression model

model_1 <- glm(
  outcome ~ distance + three + shottype + contested + num_contesters,
  data = model_df,
  family = binomial
)


# Model 1 validation predictions

validation_pred <- predict(
  model_1,
  newdata = validation_df,
  type = "response"
)

validation_logloss <- -mean(
  validation_df$outcome * log(validation_pred) +
    (1 - validation_df$outcome) * log(1 - validation_pred)
)

validation_logloss

# Second logistic regression model

model_2 <- glm(
  outcome ~ distance + three + shottype + contested +
    num_contesters + shotclock,
  data = model_df,
  family = binomial
)

validation_pred_2 <- predict(
  model_2,
  newdata = validation_df,
  type = "response"
)

validation_logloss_2 <- -mean(
  validation_df$outcome * log(validation_pred_2) +
    (1 - validation_df$outcome) * log(1 - validation_pred_2)
)

validation_logloss_2

# Third logistic regression model

model_3 <- glm(
  outcome ~ distance + three + shottype + contested +
    num_contesters + shotclock + closestdefdist,
  data = model_df,
  family = binomial
)

validation_pred_3 <- predict(
  model_3,
  newdata = validation_df,
  type = "response"
)

validation_logloss_3 <- -mean(
  validation_df$outcome * log(validation_pred_3) +
    (1 - validation_df$outcome) * log(1 - validation_pred_3)
)

validation_logloss_3

# Fourth logistic regression model

model_4 <- glm(
  outcome ~ distance + three + shottype + contested +
    num_contesters + shotclock + closestdefdist + shooterspeed,
  data = model_df,
  family = binomial
)

validation_pred_4 <- predict(
  model_4,
  newdata = validation_df,
  type = "response"
)

validation_logloss_4 <- -mean(
  validation_df$outcome * log(validation_pred_4) +
    (1 - validation_df$outcome) * log(1 - validation_pred_4)
)

validation_logloss_4

# Fifth logistic regression model

model_5 <- glm(
  outcome ~ distance + three + shottype + contested + num_contesters + shotclock + closestdefdist + shooterspeed + dribblesbefore,
  data = model_df,
  family = binomial
)
validation_pred_5 <- predict(
  model_5, 
  newdata = validation_df,
  type = "response"
)
validation_logloss_5 <- -mean(
  validation_df$outcome * log(validation_pred_5) + (1 - validation_df$outcome) * log(1 - validation_pred_5)
)
validation_logloss_5

# Sixth logistic regression model

model_6 <- glm(
  outcome ~ distance + three + shottype + contested +
    num_contesters + shotclock + closestdefdist + shooterspeed +
    dribblesbefore + gamestate,
  data = model_df,
  family = binomial
)
validation_pred_6 <- predict(
  model_6,
  newdata = validation_df,
  type = "response"
)
validation_logloss_6 <- -mean(
  validation_df$outcome * log(validation_pred_6) +
    (1 - validation_df$outcome) * log(1 - validation_pred_6)
)
validation_logloss_6

# Model 7: nonlinear distance

model_7 <- glm(
  outcome ~ distance + I(distance^2) + three + shottype +
    contested + num_contesters + shotclock + closestdefdist +
    shooterspeed + dribblesbefore + gamestate,
  data = model_df,
  family = binomial
)
validation_pred_7 <- predict(
  model_7,
  newdata = validation_df,
  type = "response"
)
validation_logloss_7 <- -mean(
  validation_df$outcome * log(validation_pred_7) +
    (1 - validation_df$outcome) * log(1 - validation_pred_7)
)
validation_logloss_7

# Model 8: distance by three-point interaction

model_8 <- glm(
  outcome ~ distance + I(distance^2) + three + shottype +
    contested + num_contesters + shotclock + closestdefdist +
    shooterspeed + dribblesbefore + gamestate +
    distance:three,
  data = model_df,
  family = binomial
)
validation_pred_8 <- predict(
  model_8,
  newdata = validation_df,
  type = "response"
)
validation_logloss_8 <- -mean(
  validation_df$outcome * log(validation_pred_8) +
    (1 - validation_df$outcome) * log(1 - validation_pred_8)
)
validation_logloss_8

# Model 9: add shot location

model_9 <- glm(
  outcome ~ distance + I(distance^2) + three + shottype +
    contested + num_contesters + shotclock + closestdefdist +
    shooterspeed + dribblesbefore + gamestate +
    distance:three + locationx + locationy,
  data = model_df,
  family = binomial
)
validation_pred_9 <- predict(
  model_9,
  newdata = validation_df,
  type = "response"
)
validation_logloss_9 <- -mean(
  validation_df$outcome * log(validation_pred_9) +
    (1 - validation_df$outcome) * log(1 - validation_pred_9)
)
validation_logloss_9

# Extract defender approach measurements

extract_approach <- function(x) {
  x <- gsub("[{}]", "", x)
  parts <- strsplit(x, ",", fixed = TRUE)
  result <- matrix(as.numeric(unlist(parts)), ncol = 4, byrow = TRUE)
  
  result
}

model_approach <- extract_approach(model_df$closestdefapproach)
validation_approach <- extract_approach(validation_df$closestdefapproach)

model_df$approach_1 <- model_approach[, 1]
model_df$approach_2 <- model_approach[, 2]
model_df$approach_3 <- model_approach[, 3]
model_df$approach_4 <- model_approach[, 4]

validation_df$approach_1 <- validation_approach[, 1]
validation_df$approach_2 <- validation_approach[, 2]
validation_df$approach_3 <- validation_approach[, 3]
validation_df$approach_4 <- validation_approach[, 4]

# Model 10: add defender approach

model_10 <- glm(
  outcome ~ distance + I(distance^2) + three + shottype +
    contested + num_contesters + shotclock + closestdefdist +
    shooterspeed + dribblesbefore + gamestate +
    distance:three + locationx + locationy +
    approach_1 + approach_2 + approach_3 + approach_4,
  data = model_df,
  family = binomial
)
validation_pred_10 <- predict(
  model_10,
  newdata = validation_df,
  type = "response"
)
validation_logloss_10 <- -mean(
  validation_df$outcome * log(validation_pred_10) +
    (1 - validation_df$outcome) * log(1 - validation_pred_10)
)
validation_logloss_10

# Model 11: nonlinear defender distance

model_11 <- glm(
  outcome ~ distance + I(distance^2) + three + shottype +
    contested + num_contesters + shotclock + closestdefdist +
    I(closestdefdist^2) + shooterspeed + dribblesbefore + gamestate +
    distance:three + locationx + locationy +
    approach_1 + approach_2 + approach_3 + approach_4,
  data = model_df,
  family = binomial
)
validation_pred_11 <- predict(
  model_11,
  newdata = validation_df,
  type = "response"
)
validation_logloss_11 <- -mean(
  validation_df$outcome * log(validation_pred_11) +
    (1 - validation_df$outcome) * log(1 - validation_pred_11)
)
validation_logloss_11

# Model 12: defender distance by shot type interaction

model_12 <- glm(
  outcome ~ distance + I(distance^2) + three + shottype +
    contested + num_contesters + shotclock + closestdefdist +
    I(closestdefdist^2) + shooterspeed + dribblesbefore + gamestate +
    distance:three + locationx + locationy +
    approach_1 + approach_2 + approach_3 + approach_4 +
    closestdefdist:shottype,
  data = model_df,
  family = binomial
)
validation_pred_12 <- predict(
  model_12,
  newdata = validation_df,
  type = "response"
)
validation_logloss_12 <- -mean(
  validation_df$outcome * log(validation_pred_12) +
    (1 - validation_df$outcome) * log(1 - validation_pred_12)
)
validation_logloss_12

# Extract approach measurements for full training data

train_approach <- extract_approach(train_df$closestdefapproach)

train_df$approach_1 <- train_approach[, 1]
train_df$approach_2 <- train_approach[, 2]
train_df$approach_3 <- train_approach[, 3]
train_df$approach_4 <- train_approach[, 4]

# Final model trained on all training data

final_model <- glm(
  outcome ~ distance + I(distance^2) + three + shottype +
    contested + num_contesters + shotclock + closestdefdist +
    I(closestdefdist^2) + shooterspeed + dribblesbefore + gamestate +
    distance:three + locationx + locationy +
    approach_1 + approach_2 + approach_3 + approach_4 +
    closestdefdist:shottype,
  data = train_df,
  family = binomial
)

test_df <- read_csv(
  "testing.csv.gz",
  col_types = cols(
    contester4_id = col_character(),
    distcont4 = col_double()
  )
)

# Extract approach measurements for test data

test_approach <- extract_approach(test_df$closestdefapproach)

test_df$approach_1 <- test_approach[, 1]
test_df$approach_2 <- test_approach[, 2]
test_df$approach_3 <- test_approach[, 3]
test_df$approach_4 <- test_approach[, 4]


# Final predictions

test_pred <- predict(
  final_model,
  newdata = test_df,
  type = "response"
)

submission <- data.frame(
  shot_id = test_df$shot_id,
  make_prob = test_pred
)
write.csv(
  submission,
  "submission.csv",
  row.names = FALSE
)