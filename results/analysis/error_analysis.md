# Error analysis (test set, selected configs, seeds pooled)


## Full fine-tuning, 10% of labels

Most common confusions (true -> predicted, count over pooled seeds):

- Ragdoll -> Birman: 86
- British Shorthair -> Russian Blue: 73
- Beagle -> Basset Hound: 71
- American Pit Bull Terrier -> Staffordshire Bull Terrier: 61
- Egyptian Mau -> Bengal: 60
- Siamese -> Birman: 54
- Wheaten Terrier -> Havanese: 53
- American Pit Bull Terrier -> American Bulldog: 51
- Boxer -> American Bulldog: 51
- Staffordshire Bull Terrier -> American Pit Bull Terrier: 51

## Linear probe, 10% of labels

Most common confusions (true -> predicted, count over pooled seeds):

- Ragdoll -> Birman: 81
- Staffordshire Bull Terrier -> American Pit Bull Terrier: 80
- American Pit Bull Terrier -> Staffordshire Bull Terrier: 75
- British Shorthair -> Russian Blue: 70
- Egyptian Mau -> Bengal: 65
- Siamese -> Birman: 54
- Bengal -> Egyptian Mau: 51
- Boxer -> American Bulldog: 44
- American Pit Bull Terrier -> American Bulldog: 41
- Birman -> Ragdoll: 38

## Full fine-tuning, 25% of labels

Most common confusions (true -> predicted, count over pooled seeds):

- American Pit Bull Terrier -> Staffordshire Bull Terrier: 69
- Egyptian Mau -> Bengal: 46
- Ragdoll -> Birman: 46
- American Pit Bull Terrier -> American Bulldog: 41
- Staffordshire Bull Terrier -> American Bulldog: 41
- English Setter -> English Cocker Spaniel: 39
- British Shorthair -> Russian Blue: 38
- Beagle -> Basset Hound: 36
- Russian Blue -> Bombay: 34
- Basset Hound -> Beagle: 33

## Linear probe, 25% of labels

Most common confusions (true -> predicted, count over pooled seeds):

- American Pit Bull Terrier -> Staffordshire Bull Terrier: 80
- Ragdoll -> Birman: 51
- British Shorthair -> Russian Blue: 47
- American Pit Bull Terrier -> American Bulldog: 45
- Egyptian Mau -> Bengal: 44
- Staffordshire Bull Terrier -> American Bulldog: 43
- Birman -> Ragdoll: 40
- Maine Coon -> Ragdoll: 39
- Staffordshire Bull Terrier -> American Pit Bull Terrier: 38
- American Bulldog -> Boxer: 33

## Full fine-tuning, 100% of labels

Most common confusions (true -> predicted, count over pooled seeds):

- American Pit Bull Terrier -> Staffordshire Bull Terrier: 57
- American Pit Bull Terrier -> American Bulldog: 39
- Ragdoll -> Birman: 39
- Staffordshire Bull Terrier -> American Pit Bull Terrier: 36
- Birman -> Ragdoll: 35
- Staffordshire Bull Terrier -> American Bulldog: 32
- Basset Hound -> Beagle: 29
- Maine Coon -> Ragdoll: 25
- Persian -> Ragdoll: 23
- American Pit Bull Terrier -> German Shorthaired: 21

## Linear probe, 100% of labels

Most common confusions (true -> predicted, count over pooled seeds):

- American Pit Bull Terrier -> Staffordshire Bull Terrier: 68
- Ragdoll -> Birman: 51
- Egyptian Mau -> Bengal: 44
- Birman -> Ragdoll: 43
- Staffordshire Bull Terrier -> American Pit Bull Terrier: 41
- Staffordshire Bull Terrier -> American Bulldog: 40
- Maine Coon -> Ragdoll: 36
- American Pit Bull Terrier -> American Bulldog: 35
- British Shorthair -> Russian Blue: 34
- Siamese -> Birman: 29
