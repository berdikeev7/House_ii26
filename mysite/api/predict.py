from fastapi import APIRouter
import joblib
from mysite.database.schema import HousePredictSchema

predict_router = APIRouter(prefix="/predict", tags=["predict"])

model = joblib.load('mysite/mi_model/model.pkl')
scaler = joblib.load('mysite/mi_model/scaler.pkl')

neighborhood_list = ['Blueste', 'BrDale', 'BrkSide', 'ClearCr', 'CollgCr' ,'Crawfor',
                     'Edwards', 'Gilbert', 'IDOTRR', 'MeadowV', 'Mitchel', 'NAmes',
                     'NPkVill', 'NWAmes', 'NoRidge', 'NridgHt', 'OldTown', 'SWISU',
                     'Sawyer', 'SawyerW', 'Somerst', 'StoneBr', 'Timber', 'Veenker']


@predict_router.post("/")
async def predict(house: HousePredictSchema):
    house_dict = house.dict()

    neighborhood = house_dict.pop("Neighborhood")
    neighborhood_1_0 = [
        1 if neighborhood == i else 0 for i in neighborhood_list
    ]

    data = list(house_dict.values()) + neighborhood_1_0

    scaled_data = scaler.transform([data])
    print(scaled_data)
    pred = model.predict(scaled_data)[0]
    return {'predict price': house_dict, 'price': round(pred, 2)}
