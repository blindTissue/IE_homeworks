from dataset import AsrDataset
from model import LSTM_ASR
from main import collate_fn
from torch.utils.data import DataLoader
ds = AsrDataset("../data/clsp.trnscr", feature_type="quantized", feature_file="../data/clsp.trnlbls",
           feature_label_file="../data/clsp.lblnames")

dl = DataLoader(ds, batch_size=2, shuffle=True, collate_fn=collate_fn)
model = LSTM_ASR()
for batch in dl:
    print(batch)
    out = model(batch[1])
    print(out.shape)
    break
