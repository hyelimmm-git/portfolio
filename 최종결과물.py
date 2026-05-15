import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
import shapefile  # pysh
import matplotlib.patheffects as path_effectsp

# 그래프 배경 스타일 설정 (눈금선을 넣어서 수치 파악이 쉽도록 함)
sns.set_style("whitegrid")

# 출력 짤림 방지
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

# 한글 폰트 설정 (Windows 기본)
plt.rcParams["font.family"] = "Malgun Gothic"

# 마이너스 기호 깨짐 방지
plt.rcParams["axes.unicode_minus"] = False

'''
#### 데이터 병합
1. MySQL을 이용하여 2018.csv, 2019.csv, 2020.csv, 2021.csv, 2022.csv, 2023.csv, 2024.csv 병합

create table unions as
select *
from `2018`
union ALL
select *
from `2019`
union ALL
select *
from `2020`
union ALL
select *
from `2021`
union ALL
select *
from `2022`
union ALL
select *
from `2023`
union ALL
select *
from `2024`


2. 병합한 테이블을 unions.csv로 내보내기 완료
'''

# 원본 데이터 불러오기
prop = pd.read_csv("unions.csv")

# 작업용 복사본 생성
prop_copy = prop.copy()

# 컬럼명 정리
prop_copy = prop_copy.rename(columns={
    "접수연도": "RCPT_YR",
    "자치구코드": "CGG_CD",
    "자치구명": "CGG_NM",
    "법정동코드": "STDG_CD",
    "법정동명": "STDG_NM",
    "지번구분": "LOTNO_SE",
    "지번구분명": "LOTNO_SE_NM",
    "본번": "MNO",
    "부번": "SNO",
    "건물명": "BLDG_NM",
    "계약일": "CTRT_DAY",
    "물건금액(만원)": "THING_AMT",
    "건물면적(㎡)": "ARCH_AREA",
    "토지면적(㎡)": "LAND_AREA",
    "층": "FLR",
    "권리구분": "RGHT_SE",
    "취소일": "RTRCN_DAY",
    "건축년도": "ARCH_YR",
    "건물용도": "BLDG_USG",
    "신고구분": "DCLR_SE",
    "신고한 개업공인중개사 시군구명": "OPBIZ_RESTAGNT_SGG_NM"
}
)

# 취소건 필터링
prop_copy = prop_copy[prop_copy["RTRCN_DAY"].isna()]

# 컬럼 삭제
prop_copy = prop_copy.drop(columns=["DCLR_SE", "OPBIZ_RESTAGNT_SGG_NM"])

# 취소일 컬럼 삭제
prop_copy = prop_copy.drop(columns=['RTRCN_DAY'])

# 계약일의 형태를 YYYY-MM 형태로 변경
prop_copy["CTRT_MONTH"] = pd.to_datetime(prop_copy["CTRT_DAY"]).dt.to_period('M')

# 기존 계약일 컬럼 삭제
prop_copy = prop_copy.drop(columns=['CTRT_DAY'])

# 본번, 부번, 건물명 null값을 unknown으로 처리

prop_copy['MNO'] = prop_copy['MNO'].fillna('UNKNOWN')
prop_copy['SNO'] = prop_copy['SNO'].fillna('UNKNOWN')
prop_copy['BLDG_NM'] = prop_copy['BLDG_NM'].fillna('UNKNOWN')

prop_copy.head(100)

# 권리구분 null값을 하이픈 처리
prop_copy['RGHT_SE'] = prop_copy['RGHT_SE'].fillna('-')

prop_copy.head(15)

# 토지면적 형변환
prop_copy['LAND_AREA'] = prop_copy['LAND_AREA'].astype('Float64')

# 파생컬럼 1 : '건물연식(BD_AGE)' = 접수년도(RCPT_YR) - 건축년도(ARCH_YR)
prop_copy['BD_AGE'] = prop_copy['RCPT_YR'] - (prop_copy['ARCH_YR'].astype('Int64')) # Int64를 써서 결측값도 같이 있는 상태에서 정수로 변경


# 파생컬럼 2 : '평 수(K_SQ)' = 건물면적 / 3.3
prop_copy['K_SQ'] = (prop_copy['ARCH_AREA'] / 3.3).round(1)


# 파생컬럼 3: '평당 가격(PRICE_PER_KSQ)' = 매물가격(THING_AMT) / 평 수(K_SQ)
prop_copy['PRICE_PER_KSQ'] = prop_copy['THING_AMT'] / prop_copy['K_SQ']


# 파생컬럼 4: '프리미엄(is_PM)' = 3Q + IQR * 1.5 의 값으로 프리미엄과 프리미엄이 아닌 데이터 구분(True/False)

def high_outlier_idx_group(s, weight=1.5):
    q25 = np.percentile(s.values, 25)
    q75 = np.percentile(s.values, 75)
    iqr = q75 - q25
    high = q75 + iqr * weight
    return s.index[s > high]

pm_idx = prop_copy.groupby(["CGG_NM","BLDG_USG"])["THING_AMT"].apply(high_outlier_idx_group)
pm_idx = pm_idx.explode().astype(int)  # index 모음

prop_copy["is_PM"] = prop_copy.index.isin(pm_idx)

# 전처리 완료된 데이터프레임 생성
prop_inline = prop_copy.copy()

# 작업용 복사본 생성
qtr_volume = prop_inline.copy()

# 작업용 데이터 프레임 계약일 문자형으로 변경 : datetime 모듈 사용하기 위해서 변경함.
qtr_volume['CTRT_MONTH'] = qtr_volume['CTRT_MONTH'].astype(str)

#CTRT_MONTH을 datetime 형식으로 변환(str->datetime)
qtr_volume["CTRT_MONTH"] = pd.to_datetime(qtr_volume["CTRT_MONTH"], errors="coerce")

#2018 접수 데이터만 필터링
qtr_2018 = qtr_volume[qtr_volume["RCPT_YR"] == 2018]

# 2017.11 이전 계약 건수 확인
prev_in_2018 = qtr_2018[
    ((qtr_2018["CTRT_MONTH"].dt.year == 2017) &
    (qtr_2018["CTRT_MONTH"].dt.month <= 10)) |
    (qtr_2018["CTRT_MONTH"].dt.year < 2017)
]
#비율 계산
prev_count = len(prev_in_2018)
total_2018_count = len(qtr_volume)
prev_ratio = prev_count / total_2018_count * 100


#[데이터 준비] 분석용 데이터 COPY
analysis_data = qtr_volume.copy()

#분석 범위 (2018년~2024년) 
#최종 분석용 데이터 정리_분석용데이터를 2018~2024 필터링 조건으로 걸러내기
analysis_data_filtered = analysis_data[analysis_data['CTRT_MONTH'] >= '2018-01-01'].copy()

# 연도+분기 정보가 담긴 컬럼 제작
analysis_data_filtered['CTRT_QUARTER'] = analysis_data_filtered['CTRT_MONTH'].dt.to_period('Q')

# 분기별 거래량 수 집계를 위해 quarterly_counts라는 요약테이블 제작
quarterly_counts = analysis_data_filtered.groupby('CTRT_QUARTER').size().reset_index(name='거래량')

# 분기별 거래량 수 집계를 위해 quarterly_counts라는 요약테이블 제작
quarterly_counts = analysis_data_filtered.groupby('CTRT_QUARTER').size().reset_index(name='거래량')

# 1. 현재 분기의 거래량 - 2018년 1분기의 거래량
plot_for_data2 = quarterly_counts.iloc[:-1].copy() # 24-1분기 제외한 버전
plot_for_data2['QUARTER_str'] = plot_for_data2['CTRT_QUARTER'].astype(str) # 분기를 문자열로 변환-혹시라도 그래프로 그릴때 깨지거나 오류가 생길까봐 걱정되서 변환

# 1-1. 2018년 1분기 데이터 선택
standard_quarter = plot_for_data2.loc[plot_for_data2['QUARTER_str'] == '2018Q1', '거래량'].values[0] # 2018년 1분기 데이터를 리스트 형태로 반환하기 때문에 values를 붙여서 리스트로 반환하고 첫번째 값을 가져옴

# 1-2. 2018년 1분기 데이터를 기준으로 각 연도별 분기의 데이터와의 차이를 계산
plot_for_data2['2018년 1분기 거래량과의 차이'] = plot_for_data2['거래량'] - standard_quarter

# 2. 꺾은선 그래프 제작
plt.figure(figsize=(15, 7))
sns.lineplot(data=plot_for_data2,
            x='QUARTER_str',
            y='2018년 1분기 거래량과의 차이',
            marker='o', # 모든 데이터에 똑같이 동그라미 점을 찍기 위해 단수로 작성, 복수로 쓰면 그룹마다 다르게 찍혀요:)
            linewidth=2.5,
            color='darkblue')

plt.title('2018-2024 분기별 부동산 거래 증감량 추이 (2018년 1분기 대비)', fontsize=23, fontweight='bold', pad=20)
plt.xlabel('분기', fontsize=12, fontweight='bold')
plt.ylabel('증감 건수 (건)', fontsize=12, fontweight='bold')
plt.axhline(0, color='gray', linestyle='--', linewidth=1.5, alpha=0.6)

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 1. 현재 분기의 거래량 - 2018년 1분기의 거래량
plot_for_data4 = quarterly_counts.copy()
plot_for_data4['QUARTER_str'] = plot_for_data4['CTRT_QUARTER'].astype(str) # 분기를 문자열로 변환-혹시라도 그래프로 그릴때 깨지거나 오류가 생길까봐 걱정되서 변환

# 1-1. 2018년 1분기 데이터 선택
standard_quarter = plot_for_data4.loc[plot_for_data4['QUARTER_str'] == '2018Q1', '거래량'].values[0] # 2018년 1분기 데이터를 리스트 형태로 반환하기 때문에 values를 붙여서 리스트로 반환하고 첫번째 값을 가져옴

# 1-2. 2018년 1분기 데이터를 기준으로 각 연도별 분기의 데이터와의 차이를 계산
plot_for_data4['2018년 1분기 거래량과의 차이'] = plot_for_data4['거래량'] - standard_quarter

# 2. 꺾은선 그래프 제작
plt.figure(figsize=(15, 7))
sns.lineplot(data=plot_for_data4,
            x='QUARTER_str',
            y='2018년 1분기 거래량과의 차이',
            marker='o', # 모든 데이터에 똑같이 동그라미 점을 찍기 위해 단수로 작성, 복수로 쓰면 그룹마다 다르게 찍혀요:)
            linewidth=2.5,
            color='darkblue')

plt.title('2018-2024 분기별 부동산 거래 증감량 추이 (2018년 1분기 대비)', fontsize=23, fontweight='bold', pad=20)
plt.xlabel('분기', fontsize=12, fontweight='bold')
plt.ylabel('증감 건수 (건)', fontsize=12, fontweight='bold')
plt.axhline(0, color='gray', linestyle='--', linewidth=1.5, alpha=0.6)

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 법정동 별 건물용도 별 접수연도 별 평당 가격의 기초통계량 테이블 생성
YR_REGION_SUMMARY = prop_inline.groupby(['CGG_NM','STDG_NM','BLDG_USG','RCPT_YR'])['PRICE_PER_KSQ'].describe().reset_index()

# 중앙값 이름 변경
YR_REGION_SUMMARY.rename(columns={'50%': 'MEDIAN_PRICE'}, inplace=True)

# 수익률 만들기 
YR_REGION_SUMMARY['PROFIT_PCT'] = (
    YR_REGION_SUMMARY.groupby(['STDG_NM', 'BLDG_USG'])['MEDIAN_PRICE']
    .pct_change().round(4) * 100
)

# 수익률의 표준편차 만들기 
CAL_FOR_CV = prop_inline.groupby(['CGG_NM','STDG_NM','BLDG_USG','RCPT_YR'])['PRICE_PER_KSQ'].agg(['mean', 'std']).reset_index()

# CV 구하기
CAL_FOR_CV['CV'] = CAL_FOR_CV['std'] / CAL_FOR_CV['mean']


#YR_REGION_SUMMARY_VS 시각화 위해서 DF 새로 생성: (자치구, 건물용도, 거래년도 별 평당가 중앙값)

tmp = prop_inline.copy()

YR_REGION_SUMMARY_VS = (
    tmp
    .groupby(["CGG_NM", "BLDG_USG", "RCPT_YR"])
    .agg(
        MEDIAN_PRICE=("PRICE_PER_KSQ", "median")
    )
    .reset_index()
)

#prop_no_premium DF 생성
tmp["is_PM"] = prop_inline["is_PM"]
prop_no_premium = tmp[tmp["is_PM"] == False]

prop_no_premium["MEDIAN_PRICE_PER_KSQ"] = (
    prop_no_premium
    .groupby(["CGG_NM", "STDG_NM" ,"BLDG_USG"])["PRICE_PER_KSQ"]
    .transform("median")
)


# 법정동 별 건물용도 별 접수연도 별 평당 가격의 기초통계량 테이블 생성
NP_SUMMARY = prop_no_premium.groupby(['CGG_NM','STDG_NM','BLDG_USG','RCPT_YR'])['PRICE_PER_KSQ'].describe().reset_index()

# 중앙값 이름 변경
NP_SUMMARY.rename(columns={'50%': 'MEDIAN_PRICE'}, inplace=True)

# 가격변동률 만들기 
NP_SUMMARY['PROFIT_PCT'] = (
    NP_SUMMARY.groupby(['STDG_NM', 'BLDG_USG'])['MEDIAN_PRICE']
    .pct_change().round(4) * 100
)

# 가격변동률의 표준편차 만들기 
NP_CAL_FOR_CV = prop_no_premium.groupby(['CGG_NM','STDG_NM','BLDG_USG','RCPT_YR'])['PRICE_PER_KSQ'].agg(['mean', 'std']).reset_index()

# CV 구하기
NP_CAL_FOR_CV['CV'] = NP_CAL_FOR_CV['std'] / NP_CAL_FOR_CV['mean']

# 상위 1% 프리미엄 제외한 나머지 거래량의 추이 시각화 
# (자치구별 평당가 중앙값)

### print("전체 거래 수:", len(prop_inline))
### print("프리미엄 제외 후:", len(prop_no_premium))
### print("제외된 거래 수:", len(prop_inline) - len(prop_no_premium))

#YR_REGION_SUMMARY_NO_PREMIUM 프리미엄 거래 제외한 DF 생성
YR_REGION_SUMMARY_NO_PREMIUM = (
    prop_no_premium
    .groupby(["CGG_NM", "BLDG_USG"])
    .agg(
        MEDIAN_PRICE=("PRICE_PER_KSQ", "median")
    )
    .reset_index()
)

#프리미엄 거래 제외 전후 비교 시각화
compare_df = pd.concat(
    [
        YR_REGION_SUMMARY_VS.assign(TYPE="전체 거래"),
        YR_REGION_SUMMARY_NO_PREMIUM.assign(TYPE="상위 1% 제외")
    ],
    ignore_index=True
)

#건물용도별 값의 평균으로 시각화
plt.figure(figsize=(16, 8))

sns.barplot(
    data=compare_df,
    x="CGG_NM",
    y="MEDIAN_PRICE",
    hue="TYPE",
    errorbar=None
)

plt.title("자치구별 평당 가격 중앙값 비교 (프리미엄 거래 영향)", fontsize=21, fontweight='bold', pad=20)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#평당가 중앙값 상위 5개 자치구 선별
top5_CGG = (
    tmp
    .groupby("CGG_NM")["PRICE_PER_KSQ"]
    .median()
    .sort_values(ascending=False)
    .head(5)
)

#자치구별 (건물용도별) 평당가 중앙값 막대그래프 분리
sns.barplot(
    data=YR_REGION_SUMMARY_VS[
        YR_REGION_SUMMARY_VS["CGG_NM"].isin(top5_CGG.index)
    ],
    x="CGG_NM",
    y="MEDIAN_PRICE",
    hue="BLDG_USG",
    errorbar=None
)

plt.xlabel("자치구")
plt.ylabel("평당 중앙값 (단위: 만원)")
plt.title("평당가 중앙값 상위 5개 자치구 (건물용도별)")
plt.xticks(rotation=45)
plt.legend(title="건물용도", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.show()

# 자치구 별 연도 별 거래건수 테이블 생성
YR_REGION_CNT = prop_inline.groupby(['CGG_NM','RCPT_YR']).size().reset_index(name='거래건수')

# 자치구 별 거래량 상위 5개 자치구
region_top5 = prop_inline.groupby(['CGG_NM']).size().reset_index(name='거래건수').sort_values(by= '거래건수',ascending=False)
region_top5 = region_top5.head(5)

# 자치구 별 거래량 하위 5개 자치구
region_bottom5 = prop_inline.groupby(['CGG_NM']).size().reset_index(name='거래건수').sort_values(by= '거래건수',ascending=True)
region_bottom5 = region_bottom5.head(5)


# 상위 / 하위 5개 자치구의 가격 변동률 및 CV(변동계수) 시각화: 막대그래프, 선 그래프
## 1. 상/하위 5개 자치구의 이름을 추출해서 리스트로 저장
top5_CGG_NM = region_top5['CGG_NM'].unique() # 거래량 상위 5개 자치구의 이름
bottom5_CGG_NM = region_bottom5['CGG_NM'].unique() # 거래량 하위 5개 자치구의 이름

## 2. YR_REGION_SUMMARY 데이터프레임에서 상/하위 5개 지역만 필터링
combined_CGG_NM = list(top5_CGG_NM) + list(bottom5_CGG_NM)

## 2-1. 시각화를 위해 10개 자치구의 가격변동률과 중앙값 등의 정보가 담긴 df_for_viz_1 생성
df_for_viz_1 = YR_REGION_SUMMARY[YR_REGION_SUMMARY['CGG_NM'].isin(combined_CGG_NM)].copy()

## 2-2. df_for_viz_1에서 다시 top5, bootom5 그룹화
df_for_viz_1['CGG_GROUP'] = np.where(df_for_viz_1['CGG_NM'].isin(top5_CGG_NM),'거래량 상위 5개 자치구','거래량 하위 5개 자치구')

## 2-3. df_for_viz_1과 CAL_FOR_CV 병합
df_visualize = pd.merge(
    df_for_viz_1,
    CAL_FOR_CV[['CGG_NM','STDG_NM', 'BLDG_USG', 'RCPT_YR', 'std', 'CV']],
    on=['CGG_NM','STDG_NM', 'BLDG_USG', 'RCPT_YR'],
    how='left'
)

## 2-4. 가격변동률을 2019~2024년 데이터로 필터링한 최종 시각화용 df
df_final_viz = df_visualize[(df_visualize['RCPT_YR'] >= 2019)].copy()

# 데이터 필터링 (2024년 아파트 데이터만 필터링)
df_APT_24 = YR_REGION_SUMMARY[
    (YR_REGION_SUMMARY['BLDG_USG'] == '아파트') &
    (YR_REGION_SUMMARY['RCPT_YR'] == 2024)
].copy()

# 전체 기간(2018-24)동안 거래량 기준으로 거래량 상/하위 5개 자치구 리스트화
top5_list = region_top5['CGG_NM'].tolist() # tolist() : Pandas의 **Series(열)**나 Numpy의 배열(Array) 데이터를 파이썬의 기본 리스트(List) 형태로 바꿔주는 함수
bottom5_list = region_bottom5['CGG_NM'].tolist()

# 자치구별로 가격변동률의 중앙값을 계산하고 내람차순으로 정렬
df_APT_24_mid = df_APT_24.groupby('CGG_NM')['PROFIT_PCT'].median().reset_index()
df_APT_24_mid = df_APT_24_mid.sort_values(by='PROFIT_PCT', ascending=False)

# 정렬된 데이터 순서에 맞춰 전체 기간동안의 거래량 상/하위 5개 지역에 다른 색으로 색칠
colors = [] # 25개 자치구에 칠할 색상을 저장하는 곳
for district in df_APT_24_mid['CGG_NM']:
    if district in top5_list:
        colors.append("#EB6C6A") # 거래량 상위: 연한 붉은색
    elif district in bottom5_list:
        colors.append("#527CEF") # 거래량 하위: 연한 파란색
    else:
        colors.append('#D3D3D3') # 나머지: 연한 회색

# 시각화
plt.figure(figsize=(16,22))

ax = sns.barplot(
    data=df_APT_24_mid,
    x='PROFIT_PCT',
    y='CGG_NM',
    palette=colors,
    errorbar=None
)

# 글씨가 작성될 수 있도록, x축의 최댓/최솟값을 기준으로 더 넗힘
min_val = df_APT_24_mid['PROFIT_PCT'].min()
max_val = df_APT_24_mid['PROFIT_PCT'].max()
ax.set_xlim(min_val - 1.0, max_val + 1.0)

# 숫자(가격변동률) 강제 압력
for i, val in enumerate(df_APT_24_mid['PROFIT_PCT']): # 막대의 순서(상단부터)에 맞춰 순서(i)와 가격변동률(val) 꺼냄
    # val이 양수라면 막대보다 오른쪽으로 0.3만큼 떨어진 곳에, 음수라면 막대보다 왼쪽으로 0.3만큼 떨어진 곳에 위치하도록 함
    if val >= 0:
        offset = 0.1
    else:
        offset = -0.1
    align = 'left'

    if val >= 0: # 글자를 왼쪽으로 써나갈지, 오른쪽으로 써나갈지 결정
        align = 'left'
    else:
        align = 'right'

    ax.text(
        val + offset, # 가격변동률이 작성될 위치의 x 좌표
        i, # 가격변동률이 작성될 위치의 y 좌표
        f'{val:.2f}', # 가격변동률은 소숫점 아래 둘째 자리까지 출력
        va='center', # 글자와 막대가 같은 선상에 있도록 조정
        ha=align, # 가격변동률을 정렬할 때, 왼쪽/오른쪽 기준을 쓰는 변수 => ha
        fontsize=13,
        fontweight='bold'
    )

# 제목
plt.title('2024년 서울 아파트 매매가 변동률', loc='left', fontsize=32, fontweight='bold', pad=50)
plt.text(0, 1.02, '단위: %', transform=ax.transAxes, fontsize=12, color='gray')

# 0점을 기준으로 중앙 세로선을 그어 가독성 높이기
plt.axvline(0, color='black', linewidth=0.8, alpha=0.5)

# x축 눈금을 상단으로 이동
ax.xaxis.tick_top()

# 축 이름 삭제
ax.set_xlabel(None)
ax.set_ylabel(None)

# y축에 있는 법정동명 크기 조정
ax.set_yticklabels(ax.get_yticklabels(), fontsize=17, fontweight='bold')

# 테두리와 축 정리
sns.despine(ax=ax, left=False, bottom=True, top=False, right=True)

plt.show()


# 아파트의 가격변동률 추이 및 CV 시각화 - 가격변동률

# 1. 아파트 데이터만 필터링
df_APT = df_final_viz[df_final_viz['BLDG_USG'] == '아파트'].copy()

# 2. 시각화
# 2-1. 상/하위 그룹 구분
groups = ['거래량 상위 5개 자치구', '거래량 하위 5개 자치구']

# 2-2. 상위그룹의 그래프 제작
top_group = df_APT[df_APT['CGG_GROUP']=='거래량 상위 5개 자치구']

# 2-3. 가격변동률(꺾은선 그래프)
plt.figure(figsize=(15, 6))
sns.lineplot(data=top_group, x='RCPT_YR', y='PROFIT_PCT', hue='CGG_NM',
            marker='o', linewidth=3, palette='tab10', errorbar=None)

plt.axhline(0, color='gray', linestyle='--', linewidth=1.5, alpha=0.6)
plt.title('거래량 상위 5개 자치구의 아파트 가격 변동률 (%)', fontsize=23, pad=20, fontweight='bold') # pad는 제목과 그래프 사이의 간격을 띄우는 변수
plt.xlabel('접수 연도', fontsize=13, fontweight='bold')
plt.ylabel('가격 변동률 (%)', fontsize=13, fontweight='bold')
plt.legend(title='자치구', loc='upper left', bbox_to_anchor=(1, 1))
plt.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# 아파트의 가격변동률 추이 및 CV 시각화 - 가격변동률

# 1. 아파트 데이터만 필터링
df_APT = df_final_viz[df_final_viz['BLDG_USG'] == '아파트'].copy()

# 2. 시각화
# 2-1. 상/하위 그룹 구분
groups = ['거래량 상위 5개 자치구', '거래량 하위 5개 자치구']

# 2-2. 하위그룹의 그래프 제작
bottom_group = df_APT[df_APT['CGG_GROUP']=='거래량 하위 5개 자치구']

# 2-3. 가격변동률(꺾은선 그래프)
plt.figure(figsize=(15, 6))
sns.lineplot(data=bottom_group, x='RCPT_YR', y='PROFIT_PCT', hue='CGG_NM',
            marker='o', linewidth=3, palette='tab10', errorbar=None)

plt.axhline(0, color='gray', linestyle='--', linewidth=1.5, alpha=0.6)
plt.title('거래량 하위 5개 자치구의 아파트 가격 변동률 (%)', fontsize=23, pad=20, fontweight='bold')
plt.xlabel('접수 연도', fontsize=13, fontweight='bold')
plt.ylabel('가격 변동률 (%)', fontsize=13, fontweight='bold')
plt.legend(title='자치구', loc='upper left', bbox_to_anchor=(1, 1))
plt.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# 지도 시각화
# 1) unions.csv 집계
df = prop_no_premium.copy() 

CGG_ststs = (
    df.groupby("CGG_NM")
    .agg(mean_price_per_m2=("PRICE_PER_KSQ", "median"))
    .reset_index()
)

# 2) shapefile 로드
sf = shapefile.Reader("./DA_SIG_202406.shp", encoding="euc-kr")
fields = [f[0] for f in sf.fields[1:]]

# 3) "구이름 -> 값" 딕셔너리로 만들어서 shape 돌면서 색 입히기
val_map = dict(zip(CGG_ststs["CGG_NM"], CGG_ststs["mean_price_per_m2"]))

patches, colors = [], []
for sr in sf.shapeRecords():
    name = sr.record[fields.index("SIGUNGU_NM")]
    val = val_map.get(name, np.nan)

    shp = sr.shape
    pts = np.array(shp.points)
    parts = list(shp.parts) + [len(pts)]

    for p0, p1 in zip(parts[:-1], parts[1:]):
        ring = pts[p0:p1]
        patches.append(Polygon(ring, closed=True))
        colors.append(val)

# 도화지 배경설정 및 사이즈 조정
fig, ax = plt.subplots(figsize=(9, 9), facecolor="gainsboro")
ax.set_facecolor("gainsboro")

pc = PatchCollection(patches, cmap="YlOrRd", linewidths=0.3, edgecolor="black")
pc.set_array(np.array(colors, dtype=float))
ax.add_collection(pc)


# 축 범위 강제(안 하면 안 보일 수 있음)
xmin, ymin, xmax, ymax = sf.bbox
ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

ax.set_aspect("equal")
ax.axis("off")
plt.colorbar(pc, ax=ax, fraction=0.03, pad=0.01, label="1평당 가격(만원)")
# plt.title("2018-2024 서울 자치구별 평당 가격 중앙값 비교", fontsize=15 ,pad=30, fontweight='bold')
fig.suptitle(
    "2018-2024 서울 자치구별 평당 가격 중앙값 비교",
    fontsize=18,
    fontweight="bold",
    x=0.5,
    y=0.83,
)

plt.tight_layout(rect=[0, 0, 1, 0.9])
plt.show()

# 거래량 기준 히트맵 시각화

# 지도 시각화
# 1) unions.csv 집계
count_trade = prop_inline.copy()

count_trade["ARCH_AREA"] = pd.to_numeric(count_trade["ARCH_AREA"], errors="coerce")
count_trade["THING_AMT"] = pd.to_numeric(count_trade["THING_AMT"], errors="coerce")
count_trade = count_trade[count_trade["ARCH_AREA"] > 0].copy()


agg = (count_trade.groupby("CGG_NM")
         .agg(count_of_contracts=("PRICE_PER_KSQ", "count"))
         .reset_index())

# 2) shapefile 로드
sf = shapefile.Reader("./DA_SIG_202406.shp", encoding="euc-kr")
fields = [f[0] for f in sf.fields[1:]]

# 3) "구이름 -> 값" 딕셔너리로 만들어서 shape 돌면서 색 입히기
val_map = dict(zip(agg["CGG_NM"], agg["count_of_contracts"]))

patches, colors = [], []
for sr in sf.shapeRecords():
    name = sr.record[fields.index("SIGUNGU_NM")]
    val = val_map.get(name, np.nan)

    shp = sr.shape
    pts = np.array(shp.points)
    parts = list(shp.parts) + [len(pts)]

    for p0, p1 in zip(parts[:-1], parts[1:]):
        ring = pts[p0:p1]
        patches.append(Polygon(ring, closed=True))
        colors.append(val)

# 도화지 배경설정 및 사이즈 조정
fig, ax = plt.subplots(figsize=(9, 9),facecolor='gainsboro')
ax.set_facecolor('gainsboro')

pc = PatchCollection(patches, cmap="GnBu", linewidths=0.3, edgecolor="black")
pc.set_array(np.array(colors, dtype=float))
ax.add_collection(pc)

# 자치구 이름 컬럼 위치 찾기
name_idx = fields.index("SIGUNGU_NM")

for sr in sf.shapeRecords():
    name = sr.record[name_idx]
    shp = sr.shape
    pts = np.array(shp.points)



# 축 범위 강제(안 하면 안 보일 수 있음)
xmin, ymin, xmax, ymax = sf.bbox
ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

ax.set_aspect("equal")
ax.axis("off")
plt.colorbar(pc, ax=ax, fraction=0.03, pad=0.01, label="거래량(건)")
fig.suptitle(
    "2018-2024 서울 자치구별 거래량 비교",
    fontsize=18,
    fontweight="bold",
    x=0.5,
    y=0.83,
)

plt.tight_layout(rect=[0, 0, 1, 0.9])
plt.show()


### 페르소나 1 ###

# 1. 원하는 자치구+동 리스트 설정
target_CGG = ['성동구', '광진구']
target_STDG =['성수동2가', '송정동', '자양동', '행당동', '구의동']

# 2. 특정 건물 유형 데이터 중 해당 자치쿠+동의 데이터만 선택
df_CGG_STDG_filtered_01 = NP_SUMMARY[
	(NP_SUMMARY['BLDG_USG'] == '아파트')
	& (NP_SUMMARY['CGG_NM'].isin(target_CGG))
	& (NP_SUMMARY['STDG_NM'].isin(target_STDG))
].copy()

# 3. 시각화
plt.figure(figsize=(15, 6))

# x축은 '접수 연도', 구분선(hue)은 '동 이름'으로 설정
sns.lineplot(data=df_CGG_STDG_filtered_01, x='RCPT_YR', y='PROFIT_PCT', hue='STDG_NM',
            marker='o', linewidth=3, palette='Set2', errorbar=None)

# 기존 스타일 가이드 유지
plt.axhline(0, color='gray', linestyle='--', linewidth=1.5, alpha=0.6)
plt.title(f'{target_CGG[0]},{target_CGG[1]}의 법정동별 아파트 가격 변동률 (%)', fontsize=23, pad=20, fontweight='bold')
plt.xlabel('접수 연도', fontsize=13, fontweight='bold')
plt.ylabel('가격 변동률 (%)', fontsize=13, fontweight='bold')
plt.legend(title='법정동', loc='upper left', bbox_to_anchor=(1, 1))
plt.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

#동네 리스트
STDG_NM_list1 = ['성수동2가', '송정동', '자양동', '행당동', '구의동']

# 페르소나 1 필터링
prop_persona1 = prop_inline[
    (prop_inline['is_PM']==False)&
    (prop_inline['K_SQ'].between(20, 30)) &       
    (prop_inline['THING_AMT'] <= 80000) &        
    (prop_inline['BD_AGE'] <= 15) &              
    (prop_inline['BLDG_USG'] == '아파트') &      
    (prop_inline['STDG_NM'].isin(STDG_NM_list1)) 
]

#성동구와 광진구의 평당 가격 중앙값(대표가격) 비교 <프리미엄 제거 완>
#비교위한 고객의 선호 지역군 df 생성

target_df_1 = prop_no_premium[
    prop_no_premium ["CGG_NM"].isin(["성동구", "광진구"])
]

# 데이터 필터링 (성동/광진구의 2024년 아파트 데이터만 필터링)
df_p1_APT_24 = NP_SUMMARY[
    (NP_SUMMARY['CGG_NM'].isin(['성동구','광진구']))
    & (NP_SUMMARY['BLDG_USG'] == '아파트')
    & (NP_SUMMARY['RCPT_YR'] == 2024)
].copy()

# 법정동별로 가격변동률의 중앙값을 계산하고 내람차순으로 정렬
df_p1_APT_24_mid = df_p1_APT_24.groupby('STDG_NM')['PROFIT_PCT'].median().reset_index()
df_p1_APT_24_mid = df_p1_APT_24_mid.sort_values(by='PROFIT_PCT', ascending=False)


# 정렬된 데이터 순서에 추천할 법정동 데이터에 색칠
highlight_list = ['성수동2가', '송정동', '자양동', '행당동', '구의동']
colors = [] # 법정동별로 칠할 색상을 저장하는 곳
for district in df_p1_APT_24_mid['STDG_NM']:
    if district in highlight_list:
        colors.append("#cf6aeb") # 페르소나 1에게 추천할 지역
    else:
        colors.append('#d3d3d3') # 나머지: 연한 회색

# 시각화
plt.figure(figsize=(11,9))

ax = sns.barplot(
    data=df_p1_APT_24_mid,
    x='PROFIT_PCT',
    y='STDG_NM',
    palette=colors,
    errorbar=None    
)


# 글씨가 작성될 수 있도록, x축의 최댓/최솟값을 기준으로 더 넓힘
min_val = df_p1_APT_24_mid['PROFIT_PCT'].min()
max_val = df_p1_APT_24_mid['PROFIT_PCT'].max()
ax.set_xlim(min_val - 4, max_val + 4)

# 숫자(가격변동률) 강제 압력
for i, val in enumerate(df_p1_APT_24_mid['PROFIT_PCT']): # 막대의 순서(상단부터)에 맞춰 순서(i)와 가격변동률(val) 꺼냄
    # val이 양수라면 막대보다 오른쪽으로 0.3만큼 떨어진 곳에, 음수라면 막대보다 왼쪽으로 0.3만큼 떨어진 곳에 위치하도록 함
    if val >= 0: 
        offset = 0.1 
    else:
        offset = -0.1
    align = 'left' 
    
    if val >= 0: # 글자를 왼쪽으로 써나갈지, 오른쪽으로 써나갈지 결정
        align = 'left' 
    else:
        align = 'right'
    
    ax.text(
        val + offset, # 가격변동률이 작성될 위치의 x 좌표
        i, # 가격변동률이 작성될 위치의 y 좌표
        f'{val:.2f}', # 가격변동률은 소숫점 아래 둘째 자리까지 출력
        va='center', # 글자와 막대가 같은 선상에 있도록 조정
        ha=align, # 가격변동률을 정렬할 때, 왼쪽/오른쪽 기준을 쓰는 변수 => ha
        fontsize=10, 
        fontweight='bold'
    )

# 제목
plt.title('성동/광진구의 2024년 아파트 매매가 변동률', loc='left', fontsize=28, fontweight='bold', pad=50)
plt.text(0, 1.05, '단위: %', transform=ax.transAxes, fontsize=11, color='gray')

# 0점을 기준으로 중앙 세로선을 그어 가독성 높이기
plt.axvline(0, color='black', linewidth=0.8, alpha=0.5)

# x축 눈금을 상단으로 이동
ax.xaxis.tick_top()

# 축 이름 삭제
ax.set_xlabel(None)
ax.set_ylabel(None)

# y축에 있는 법정동명 크기 조정
ax.set_yticklabels(ax.get_yticklabels(), fontsize=13, fontweight='bold')

# 테두리와 축 정리
sns.despine(ax=ax, left=False, bottom=True, top=False, right=True)

plt.show()

### 페르소나 2 ###
# 1. 원하는 자치구+동 리스트 설정
target_CGG = '관악구'
target_STDG =['신림동', '남현동', '봉천동']

# 2. 특정 건물 유형 데이터 중 해당 자치쿠+동의 데이터만 선택
df_CGG_STDG_filtered_03 = NP_SUMMARY[
	(NP_SUMMARY['BLDG_USG'] == '연립다세대')
	& (NP_SUMMARY['CGG_NM'] == target_CGG)
	& (NP_SUMMARY['STDG_NM'].isin(target_STDG))
].copy()

# 3. 시각화
plt.figure(figsize=(15, 6))

# x축은 '접수 연도', 구분선(hue)은 '동 이름'으로 설정
sns.lineplot(data=df_CGG_STDG_filtered_03, x='RCPT_YR', y='PROFIT_PCT', hue='STDG_NM',
            marker='o', linewidth=3, palette='Set2', errorbar=None)

# 기존 스타일 가이드 유지
plt.axhline(0, color='gray', linestyle='--', linewidth=1.5, alpha=0.6)
plt.title(f'{target_CGG}의 법정동별 연립다세대 가격 변동률 (%)', fontsize=23, pad=20, fontweight='bold')
plt.xlabel('접수 연도', fontsize=13, fontweight='bold')
plt.ylabel('가격 변동률 (%)', fontsize=13, fontweight='bold')
plt.legend(title='법정동', loc='upper left', bbox_to_anchor=(1, 1))
plt.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# 1. 원하는 자치구+동 리스트 설정
target_CGG = '관악구'
target_STDG =['신림동', '남현동', '봉천동']

# 2. 특정 건물 유형 데이터 중 해당 자치쿠+동의 데이터만 선택
df_CGG_STDG_filtered_04 = NP_SUMMARY[
	(NP_SUMMARY['BLDG_USG'] == '오피스텔')
	& (NP_SUMMARY['CGG_NM'] == target_CGG)
	& (NP_SUMMARY['STDG_NM'].isin(target_STDG))
].copy()

# 3. 시각화
plt.figure(figsize=(15, 6))

# x축은 '접수 연도', 구분선(hue)은 '동 이름'으로 설정
sns.lineplot(data=df_CGG_STDG_filtered_04, x='RCPT_YR', y='PROFIT_PCT', hue='STDG_NM',
            marker='o', linewidth=3, palette='Set2', errorbar=None)

# 기존 스타일 가이드 유지
plt.axhline(0, color='gray', linestyle='--', linewidth=1.5, alpha=0.6)
plt.title(f'{target_CGG}의 법정동별 오피스텔 가격 변동률 (%)', fontsize=23, pad=20, fontweight='bold')
plt.xlabel('접수 연도', fontsize=13, fontweight='bold')
plt.ylabel('가격 변동률 (%)', fontsize=13, fontweight='bold')
plt.legend(title='법정동', loc='upper left', bbox_to_anchor=(1, 1))
plt.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# 동네 리스트
STDG_NM_list2 = ['신림동', '남현동', '봉천동']

# 페르소나 2 필터링
prop_persona2 = prop_inline[
    (prop_inline['is_PM']==False)&
    (prop_inline['THING_AMT'] <= 40000) &                    
    (prop_inline['BLDG_USG'].isin(['연립다세대', '오피스텔'])) &  
    (prop_inline['STDG_NM'].isin(STDG_NM_list2))              
]

#관악구의 평당 가격 중앙값(대표가격) 비교
#비교위한 고객의 선호 지역군 df 생성

target_df_2 = prop_no_premium[
    prop_no_premium["CGG_NM"] == "관악구"
]

# 데이터 필터링 (관악구의 2024년 연립다세대 데이터만 필터링)
df_p2_villa_24 = NP_SUMMARY[
    (NP_SUMMARY['CGG_NM'] == '관악구')
    & (NP_SUMMARY['BLDG_USG'] == '연립다세대')
    & (NP_SUMMARY['RCPT_YR'] == 2024)
].copy()

# 법정동별로 가격변동률의 중앙값을 계산하고 내람차순으로 정렬
df_p2_villa_24_mid = df_p2_villa_24.groupby('STDG_NM')['PROFIT_PCT'].median().reset_index()
df_p2_villa_24_mid = df_p2_villa_24_mid.sort_values(by='PROFIT_PCT', ascending=False)


# 정렬된 데이터 순서에 추천할 법정동 데이터에 색칠
highlight_list = ['신림동', '남현동', '봉천동']
colors = [] # 법정동별로 칠할 색상을 저장하는 곳
for district in df_p2_villa_24_mid['STDG_NM']:
    if district in highlight_list:
        colors.append("#cf6aeb") # 페르소나 2에게 추천할 지역
    else:
        colors.append('#d3d3d3') # 나머지: 연한 회색

# 시각화
plt.figure(figsize=(8,5))

ax = sns.barplot(
    data=df_p2_villa_24_mid,
    x='PROFIT_PCT',
    y='STDG_NM',
    palette=colors,
    width=0.5,
    errorbar=None    
)

# 글씨가 작성될 수 있도록, x축의 최댓/최솟값을 기준으로 더 넓힘
min_val = df_p2_villa_24_mid['PROFIT_PCT'].min()
max_val = df_p2_villa_24_mid['PROFIT_PCT'].max()
ax.set_xlim(min_val - 2, max_val + 2)

# 숫자(가격변동률) 강제 압력
for i, val in enumerate(df_p2_villa_24_mid['PROFIT_PCT']): # 막대의 순서(상단부터)에 맞춰 순서(i)와 가격변동률(val) 꺼냄
    # val이 양수라면 막대보다 오른쪽으로 0.3만큼 떨어진 곳에, 음수라면 막대보다 왼쪽으로 0.3만큼 떨어진 곳에 위치하도록 함
    if val >= 0: 
        offset = 0.1 
    else:
        offset = -0.1
    align = 'left' 
    
    if val >= 0: # 글자를 왼쪽으로 써나갈지, 오른쪽으로 써나갈지 결정
        align = 'left' 
    else:
        align = 'right'
    
    ax.text(
        val + offset, # 가격변동률이 작성될 위치의 x 좌표
        i, # 가격변동률이 작성될 위치의 y 좌표
        f'{val:.2f}', # 가격변동률은 소숫점 아래 둘째 자리까지 출력
        va='center', # 글자와 막대가 같은 선상에 있도록 조정
        ha=align, # 가격변동률을 정렬할 때, 왼쪽/오른쪽 기준을 쓰는 변수 => ha
        fontsize=10, 
        fontweight='bold'
    )

# 제목
plt.title('관악구의 2024년 연립다세대 매매가 변동률', loc='left', fontsize=24, fontweight='bold', pad=50)
plt.text(0, 1.1, '단위: %', transform=ax.transAxes, fontsize=11, color='gray')

# 0점을 기준으로 중앙 세로선을 그어 가독성 높이기
plt.axvline(0, color='black', linewidth=0.8, alpha=0.5)

# x축 눈금을 상단으로 이동
ax.xaxis.tick_top()

# 축 이름 삭제
ax.set_xlabel(None)
ax.set_ylabel(None)

# y축에 있는 법정동명 크기 조정
ax.set_yticklabels(ax.get_yticklabels(), fontsize=15, fontweight='bold')

# 테두리와 축 정리
sns.despine(ax=ax, left=False, bottom=True, top=False, right=True)

plt.show()

# 데이터 필터링 (관악구의 2024년 오피스텔 데이터만 필터링)
df_p2_villa_24 = NP_SUMMARY[
    (NP_SUMMARY['CGG_NM'] == '관악구')
    & (NP_SUMMARY['BLDG_USG'] == '오피스텔')
    & (NP_SUMMARY['RCPT_YR'] == 2024)
].copy()

# 법정동별로 가격변동률의 중앙값을 계산하고 내람차순으로 정렬
df_p2_villa_24_mid = df_p2_villa_24.groupby('STDG_NM')['PROFIT_PCT'].median().reset_index()
df_p2_villa_24_mid = df_p2_villa_24_mid.sort_values(by='PROFIT_PCT', ascending=False)


# 정렬된 데이터 순서에 추천할 법정동 데이터에 색칠
highlight_list = ['신림동', '남현동', '봉천동']
colors = [] # 법정동별로 칠할 색상을 저장하는 곳
for district in df_p2_villa_24_mid['STDG_NM']:
    if district in highlight_list:
        colors.append("#cf6aeb") # 페르소나 2에게 추천할 지역
    else:
        colors.append('#d3d3d3') # 나머지: 연한 회색

# 시각화
plt.figure(figsize=(8,5))

ax = sns.barplot(
    data=df_p2_villa_24_mid,
    x='PROFIT_PCT',
    y='STDG_NM',
    palette=colors,
    width=0.4,
    errorbar=None    
)


# 글씨가 작성될 수 있도록, x축의 최댓/최솟값을 기준으로 더 넓힘
min_val = df_p2_villa_24_mid['PROFIT_PCT'].min()
max_val = df_p2_villa_24_mid['PROFIT_PCT'].max()
ax.set_xlim(min_val - 4.5, max_val + 4.5)

# 숫자(가격변동률) 강제 압력
for i, val in enumerate(df_p2_villa_24_mid['PROFIT_PCT']): # 막대의 순서(상단부터)에 맞춰 순서(i)와 가격변동률(val) 꺼냄
    # val이 양수라면 막대보다 오른쪽으로 0.3만큼 떨어진 곳에, 음수라면 막대보다 왼쪽으로 0.3만큼 떨어진 곳에 위치하도록 함
    if val >= 0: 
        offset = 0.1 
    else:
        offset = -0.1
    align = 'left' 
    
    if val >= 0: # 글자를 왼쪽으로 써나갈지, 오른쪽으로 써나갈지 결정
        align = 'left' 
    else:
        align = 'right'
    
    ax.text(
        val + offset, # 가격변동률이 작성될 위치의 x 좌표
        i, # 가격변동률이 작성될 위치의 y 좌표
        f'{val:.2f}', # 가격변동률은 소숫점 아래 둘째 자리까지 출력
        va='center', # 글자와 막대가 같은 선상에 있도록 조정
        ha=align, # 가격변동률을 정렬할 때, 왼쪽/오른쪽 기준을 쓰는 변수 => ha
        fontsize=10, 
        fontweight='bold'
    )

# 제목
plt.title('관악구의 2024년 오피스텔 매매가 변동률', loc='left', fontsize=24, fontweight='bold', pad=50)
plt.text(0, 1.05, '단위: %', transform=ax.transAxes, fontsize=11, color='gray')

# 0점을 기준으로 중앙 세로선을 그어 가독성 높이기
plt.axvline(0, color='black', linewidth=0.8, alpha=0.5)

# x축 눈금을 상단으로 이동
ax.xaxis.tick_top()

# 축 이름 삭제
ax.set_xlabel(None)
ax.set_ylabel(None)

# y축에 있는 법정동명 크기 조정
ax.set_yticklabels(ax.get_yticklabels(), fontsize=15, fontweight='bold')

# 테두리와 축 정리
sns.despine(ax=ax, left=False, bottom=True, top=False, right=True)

plt.show()

# 1. 원하는 자치구+동 리스트 설정
target_CGG = '강동구'
target_STDG =['명일동', '고덕동', '상일동', '둔촌동', '길동']

# 2. 특정 건물 유형 데이터 중 해당 자치쿠+동의 데이터만 선택
df_CGG_STDG_filtered_07 = NP_SUMMARY[
	(NP_SUMMARY['BLDG_USG'] == '아파트')
	& (NP_SUMMARY['CGG_NM'] == target_CGG)
	& (NP_SUMMARY['STDG_NM'].isin(target_STDG))
].copy()

# 3. 시각화
plt.figure(figsize=(15, 6))

# x축은 '접수 연도', 구분선(hue)은 '동 이름'으로 설정
sns.lineplot(data=df_CGG_STDG_filtered_07, x='RCPT_YR', y='PROFIT_PCT', hue='STDG_NM',
            marker='o', linewidth=3, palette='Set2', errorbar=None)

# 기존 스타일 가이드 유지
plt.axhline(0, color='gray', linestyle='--', linewidth=1.5, alpha=0.6)
plt.title(f'{target_CGG}의 법정동별 아파트 가격 변동률 (%)', fontsize=23, pad=20, fontweight='bold')
plt.xlabel('접수 연도', fontsize=13, fontweight='bold')
plt.ylabel('가격 변동률 (%)', fontsize=13, fontweight='bold')
plt.legend(title='법정동', loc='upper left', bbox_to_anchor=(1, 1))
plt.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# 페르소나 3 조건 별 필터링

persona3 = prop_inline[
    (prop_inline['CGG_NM']=='강동구')&
    (prop_inline['BLDG_USG']=='아파트')&
    (prop_inline['BD_AGE']<=15)&
    (prop_inline['THING_AMT'] <= 200000)&
    (prop_inline['K_SQ'].between(20,40))
    ]

#강동구 내 거래량 탑5
gangdong_trade = persona3[persona3["CGG_NM"]=="강동구"].groupby(['STDG_NM']).size().reset_index(name='거래건수').sort_values(by= '거래건수',ascending=False)

# 강동구 CV 계산
gangdong_cv = CAL_FOR_CV[CAL_FOR_CV["CGG_NM"]=="강동구"]

#법정동별 연도별 평당가 중앙값을 보면 상승세인지 판단이 가능할 것!


#연도별 중앙값 계산
gangdong_trend = (
    persona3.groupby(["RCPT_YR", "STDG_NM"])["PRICE_PER_KSQ"]
    .median().reset_index()
)

#연도별 가격표

pivot=gangdong_trend.pivot(
    index="STDG_NM",
    columns="RCPT_YR",
    values="PRICE_PER_KSQ"
)

#전년대비 상승률 계산
pivot["강동구 법정동별 상승률"] = (pivot[2024] - pivot[2018]) / pivot[2018]

growth_rank=pivot["강동구 법정동별 상승률"].reset_index()

#CV와 상승률을 결합

gangdong_rank = gangdong_cv.groupby("STDG_NM")["CV"].mean().reset_index()

cv_ascending = gangdong_rank.merge(growth_rank, on="STDG_NM")

#고객에게 추천할 매물에 가장 적합한 법정동 산출: 상승률은 높고 cv는 낮을 것

gangdong_best = cv_ascending[
    (cv_ascending["CV"] <= cv_ascending["CV"].quantile(0.75)) &         #아래에서 75% 지점의 값. 너무 출렁이는 동은 빼겠다
    (cv_ascending["강동구 법정동별 상승률"] >= cv_ascending["강동구 법정동별 상승률"].quantile(0.25))   #아래에서 25% 지점 값. 상승률이 너무 낮은 동은 제외
]

gangdong_best.sort_values("강동구 법정동별 상승률", ascending=False)

#페르소나 3 추천 법정동 고르기

gangdong_rcmd = persona3[persona3["STDG_NM"].isin(gangdong_best["STDG_NM"])]

#법정동별 중앙값 추출
gangdong_price_median = (
    gangdong_rcmd.groupby("STDG_NM")["PRICE_PER_KSQ"]
    .median().reset_index()
)

# 고객에게 추천할 법정동별 1평당 가격 중앙값 시각화

plt.figure(figsize=(12,6))

sns.barplot(
    data=gangdong_price_median,
    x="STDG_NM",
    y="PRICE_PER_KSQ",
    color='#cf6aeb',
    width=0.5,
    order=gangdong_price_median.sort_values("PRICE_PER_KSQ",ascending=False)["STDG_NM"]
)

plt.title("추천 법정동별 평당 매매가 중앙값 (연식 15년 이하 아파트 기준)",fontsize= 20, fontweight='bold')
plt.xlabel("법정동")
plt.ylabel("평당 매매가의 중앙값")
plt.xticks(rotation=45)
plt.show()

# 데이터 필터링 (강동구의 2024년 아파트 데이터만 필터링)
df_gangdong_APT_24 = YR_REGION_SUMMARY[
    (YR_REGION_SUMMARY['CGG_NM'] == '강동구')
    & (YR_REGION_SUMMARY['BLDG_USG'] == '아파트')
    & (YR_REGION_SUMMARY['RCPT_YR'] == 2024)
].copy()

# 법정동별로 가격변동률의 중앙값을 계산하고 내람차순으로 정렬
df_gangdong_APT_24_mid = df_gangdong_APT_24.groupby('STDG_NM')['PROFIT_PCT'].median().reset_index()
df_gangdong_APT_24_mid = df_gangdong_APT_24_mid.sort_values(by='PROFIT_PCT', ascending=False)


# 정렬된 데이터 순서에 맞춰 전체 기간동안의 거래량 상/하위 5개 지역에 다른 색으로 색칠
highlight_list = ['명일동', '고덕동', '상일동', '둔촌동', '길동']
colors = [] # 법정동별로 칠할 색상을 저장하는 곳
for district in df_gangdong_APT_24_mid['STDG_NM']:
    if district in highlight_list:
        colors.append("#cf6aeb") # 페르소나 3에게 추천할 지역: 연한 붉은색   
    else:
        colors.append('#d3d3d3') # 나머지: 연한 회색

# 시각화
plt.figure(figsize=(12,10))

ax = sns.barplot(
    data=df_gangdong_APT_24_mid,
    x='PROFIT_PCT',
    y='STDG_NM',
    palette=colors,
    errorbar=None    
)

# 글씨가 작성될 수 있도록, x축의 최댓/최솟값을 기준으로 더 넓힘
min_val = df_gangdong_APT_24_mid['PROFIT_PCT'].min()
max_val = df_gangdong_APT_24_mid['PROFIT_PCT'].max()
ax.set_xlim(min_val - 2, max_val + 2)

# 숫자(가격변동률) 강제 압력
for i, val in enumerate(df_gangdong_APT_24_mid['PROFIT_PCT']): # 막대의 순서(상단부터)에 맞춰 순서(i)와 가격변동률(val) 꺼냄
    # val이 양수라면 막대보다 오른쪽으로 0.3만큼 떨어진 곳에, 음수라면 막대보다 왼쪽으로 0.3만큼 떨어진 곳에 위치하도록 함
    if val >= 0: 
        offset = 0.1 
    else:
        offset = -0.1
    align = 'left' 
    
    if val >= 0: # 글자를 왼쪽으로 써나갈지, 오른쪽으로 써나갈지 결정
        align = 'left' 
    else:
        align = 'right'
    
    ax.text(
        val + offset, # 가격변동률이 작성될 위치의 x 좌표
        i, # 가격변동률이 작성될 위치의 y 좌표
        f'{val:.2f}', # 가격변동률은 소숫점 아래 둘째 자리까지 출력
        va='center', # 글자와 막대가 같은 선상에 있도록 조정
        ha=align, # 가격변동률을 정렬할 때, 왼쪽/오른쪽 기준을 쓰는 변수 => ha
        fontsize=10, 
        fontweight='bold'
    )

# 제목
plt.title('강동구의 2024년 아파트 매매가 변동률', loc='left', fontsize=32, fontweight='bold', pad=50)
plt.text(0, 1.04, '단위: %', transform=ax.transAxes, fontsize=11, color='gray')

# 0점을 기준으로 중앙 세로선을 그어 가독성 높이기
plt.axvline(0, color='black', linewidth=0.8, alpha=0.5)

# x축 눈금을 상단으로 이동
ax.xaxis.tick_top()

# 축 이름 삭제
ax.set_xlabel(None)
ax.set_ylabel(None)

# y축에 있는 법정동명 크기 조정
ax.set_yticklabels(ax.get_yticklabels(), fontsize=15, fontweight='bold')

# 테두리와 축 정리
sns.despine(ax=ax, left=False, bottom=True, top=False, right=True)

plt.show()

# 페르소나1 + cv 결합
persona1_merged = pd.merge(prop_persona1, NP_CAL_FOR_CV, on=['CGG_NM','STDG_NM', 'BLDG_USG', 'RCPT_YR'], how="left")
# 페르소나2 + cv 결합
persona2_merged = pd.merge(prop_persona2, NP_CAL_FOR_CV, on=['CGG_NM','STDG_NM', 'BLDG_USG', 'RCPT_YR'], how="left")
# 페르소나3 + cv 결합
persona3_merged = pd.merge(persona3, NP_CAL_FOR_CV, on=['CGG_NM','STDG_NM', 'BLDG_USG', 'RCPT_YR'], how="left")

# 페르소나 1 매물리스트: CV가 낮고, 최근에 접수됐고, 가격이 저렴한 순서로 추출
persona1_merged[
    [
        "RCPT_YR",
        "CGG_NM",
        "STDG_NM",
        "BLDG_NM",
        "THING_AMT",
        "FLR",
        "CTRT_MONTH",
        "BD_AGE",
        "K_SQ",
        "PRICE_PER_KSQ",
        "CV"
    ]
].sort_values(by=["RCPT_YR", "CV", "THING_AMT"], ascending=[False ,True, False]).drop_duplicates(
    subset="BLDG_NM"
).reset_index(
    drop=True
).head(30)

# 페르소나 2 매물리스트: CV가 낮고, 최근에 접수됐고, 가격이 저렴한 순서로 추출
persona2_merged[
    [
        "RCPT_YR",
        "CGG_NM",
        "STDG_NM",
        "BLDG_NM",
        "THING_AMT",
        "FLR",
        "CTRT_MONTH",
        "BD_AGE",
        "K_SQ",
        "PRICE_PER_KSQ",
        "CV"
    ]
].sort_values(by=["RCPT_YR", "CV", "THING_AMT"], ascending=[False ,True, False]).drop_duplicates(
    subset="BLDG_NM"
).reset_index(
    drop=True
).head(30)

# 페르소나 3 매물리스트: CV가 낮고, 최근에 접수됐고, 가격이 저렴한 순서로 추출
persona3_merged[
    [
        "RCPT_YR",
        "CGG_NM",
        "STDG_NM",
        "BLDG_NM",
        "THING_AMT",
        "FLR",
        "CTRT_MONTH",
        "BD_AGE",
        "K_SQ",
        "PRICE_PER_KSQ",
        "CV"
    ]
].sort_values(by=["RCPT_YR", "CV", "THING_AMT"], ascending=[False ,True, False]).drop_duplicates(
    subset="BLDG_NM"
).reset_index(
    drop=True
).head(30)