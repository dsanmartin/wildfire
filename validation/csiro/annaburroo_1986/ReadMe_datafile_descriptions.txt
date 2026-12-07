
List of fuel, weather and fire behaviour variables collected during the Annaburroo 
grassland fire experiments and provided in burn period and plot average data files 
(Burn_Period_Data.csv and Plot_Average_Data.csv). Plot average data is generally 
the average of the all the burn period data for a given plot. In some cases, 
specific burn periods may be omitted from the plot average value due to missing 
or non-representative data.

Variable		Description
-------------------------------------------------------------------------------------------
FireID			Individual fire plot identification
Date.yymmdd		Date of experimental fire yy=year, mm=month, dd=day
IgnTime.hhmmss		Time of ignition,  hh=hour, mm=minutes, ss=seconds
IgnLngth.m		Ignition line length (metres), 0= point ignition fires
2mWind.ms		2-m wind speed (m s-1); average of the 4 anemometers located 
			on the corners of the experimental plot
MidFlWind.ms		Mid-flame wind speed calculated from 2-m average wind speed 
			and the wind speed profile at the time of the measurement (m s-1)
10mWind.ms		Wind speed at 10 meters in the open as an extrapolation of the 
			2-m average wind and the wind speed profile at the time of the 
			measurement (m s-1)
NE2mWind.ms		2-m wind speed (m s-1) measured at the NE corner of the experimental plot
NW2mWind.ms		2-m wind speed (m s-1) measured at the NW corner of the experimental plot	
SW2mWind.ms		2-m wind speed (m s-1) measured at the SW corner of the experimental plot	
SE2mWind.ms		2-m wind speed (m s-1) measured at the SE corner of the experimental plot	
Temp.C			Air temperature (oC) at 1.4 m during fire from the AWS weather tower
RH.%			Relative humidity (%) at 1.4 m during the fire from the AWS weather tower
CloudCov.8		Cloud cover (visual okta estimates) e.g., 2/8 represents 2 oktas 
			(two-eighths cloud cover)
FuelType		Fuel type: ER = Eriachne sp., TH = Themeda australis
FuelTreat		Fuel treatment
			E1= Eriachne sp., natural/undisturbed
			E2= Eriachne sp., grass cut at 50% of natural height and left on site,
			E3= Eriachne sp., grass cut at 50% of natural height and removed from site,
			T1= Themeda australis, natural undisturbed
			T2= Themeda australis, grass cut at 50-25 % of natural height and left on site,
			T3= Themeda australis, grass cut at 50-25% of natural height and removed from site
HeadFShape		Head fire shape 
			1=Pointed shape
			2=Parabolic shape
FuelHt.m		Fuel height (m)
FuelLoad.kgm2		Fuel load dry mass (kg m-2)
SAVR.cm			Surface area-to-volume ratio (cm-1)	
Cure.%			Degree of grass curing (%) visual estimate
DFMC.%			Dead fuel moisture content (%) measured
BurnPeriodEnd.hhmmss	Time of isopleth fire perimeter; hh=hour, mm=minutes, ss=seconds
CumDist.m		Distance head fire travel from ignition (m)
IncDist.m		Increment distance between fire perimeter isopleths (m)
FlameDpthAir.m		Flame depth interpreted from oblique aerial photographs (m)
FlameDpthGnd.m		Flame depth (m) from ground observations
FlameHt.m		Flame height (m) from ground observations
FlameAng.deg		Flame angle (degrees) from ground observations
FireDir.deg		Bearing of head fire travel (degrees)
TimeSinceIgn		Fire perimeter time since ignition (seconds)
MidTime			Mid-point time between fire spread intervals (seconds)
ROS.ms			Forward rate of spread (m s-1)
EffHFWidth.m		Effective head fire width (m) calculated as per Cheney & Gould 1995b
RSS.ms			Steady-state rate of fire spread calculated from observed rate of fire spread 
			and effective width of the fire front (FffHEWidth.m) (m s-1); see 
			Cheney and Gould 1995b)


List of variables given in annn_2mwind.csv and AWS_Data.csv.

Variable	Description
------------------------------------------------------------------------------------
AWSDate.yymmdd	Date yy=year, mm=month, dd=day.	
AWSTime.hhmmss	Time hh=hour, mm=minutes, ss=seconds.
2mAWSWind.ms	Automatic weather station 2-m wind speed (m s-1)
10mAWSWind.ms	Automatic weather station 10-m wind speed (m s-1)
10mAWSDir.deg	Automatic weather station 10-m wind direction (degrees)
Temp.C		Air temperature (oC) at 1.4 m during fire from the AWS weather tower
10mTemp.C	Air temperature (oC) measured at the AWS at 10 m height
RH.%		Relative humidity (%) at 1.4 m during the fire from the AWS weather tower
Insol.kW	Isolation (kW m-2) measured at the AWS at 1.4 m height
Time.hhmmss	Time hh=hour, mm=minutes, ss=seconds.
ExpPeriod	Timing of measurement relative to experiment. 
		pre:measurement prior to ignition; 
		fire:measurement during the experiment; 
		post: measurement after experiment concluded.
NW2mWind.ms	2-m wind speed (m s-1) measured at the NW corner of the experimental plot
NE2mWind.ms	2-m wind speed (m s-1) measured at the NE corner of the experimental plot
SE2mWind.ms	2-m wind speed (m s-1) measured at the SE corner of the experimental plot
SW2mWind.ms	2-m wind speed (m s-1) measured at the SW corner of the experimental plot



List of experimental fires by date 
Burn date	Burn date	Fire plot ident
(yymmdd)	(dd/mm/yyyy)	(fire.id)
-----------------------------------------------------------------------------------------
860730 		30/07/1986	A011, A012, A022, A052, A053, A061, A066
860731 		31/07/1986	A023, A031, A034
860801 		01/08/1986	A121
860804 		04/08/1986	A032, A033, A041, A071, A072, A073, A074, A081, A082, 
				A083, A084, A091, A092, A141, A142, A143, A144, A151, A154
860805 		05/08/1986	A152, A153, B032, B033, B041, B042, B043, B044
860806 		06/08/1986	B091, B092, B093, B094, B101, B102, B103, B104, B111, B114
860814 		14/08/1986	E14
860815 		15/08/1986	B173, B184, B201, B202, B211, B214
860816 		16/08/1986	B212, B213, B221, B224, E04, E10
860817 		17/08/1986	E03, E05, E09, E11, E15, E16, E17, E18, E21, E22
860818 		18/08/1986	B241, B242, B243, B244, B301, B302, B303, B034, C011, C012, 
				C013 C014, C061, C062, C063, C064, C111, C112
860819 		19/08/1986	C071, C081, E06, E12, F011, F02, F061, F071, F11, F16, F211, 
				F212, F221, F222
860820 		20/08/1986	F03, F04, F081, F13, F14, F18, F19, F231, F232
860821 		21/08/1986	C04, C05, C09, C10, F05, F10, F12, F15, F17
