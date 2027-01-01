// The 32 prompts and schemas measured for the wish card, unchanged.
const S=(p,extra={})=>({type:"object",properties:p,required:Object.keys(p),additionalProperties:false,...extra});
const str={type:"string"},int={type:"integer"},num={type:"number"},bool={type:"boolean"};
const arr=(items,o={})=>({type:"array",items,...o}), en=(...e)=>({type:"string",enum:e});
const opt=(p,req)=>({type:"object",properties:p,required:req,additionalProperties:false});
export const dev=[
["Invent a person.",S({name:str,age:int})],
["Classify the mood of: 'I love this phone, best thing I ever bought!'",S({sentiment:en("positive","negative","neutral"),confidence:num})],
["Extract the city and country from: 'We met in Lyon, France last May.'",S({city:str,country:str})],
["Give three colours.",S({colours:arr(str,{minItems:3,maxItems:3})})],
["Is 17 a prime number?",S({answer:bool,reason:str})],
["Describe a book.",S({title:str,author:str,year:int,genres:arr(str,{maxItems:3})})],
["Turn this into a task: 'call mum tomorrow, it is urgent'",S({title:str,priority:en("low","medium","high"),due:str})],
["Make a recipe for toast.",S({name:str,minutes:int,ingredients:arr(S({item:str,amount:str}),{maxItems:4}),steps:arr(str,{maxItems:4})})],
["Who wrote Hamlet?",S({author:str})],
["Rate the film Jaws out of 10.",S({film:str,score:int,verdict:en("skip","watch","must-watch")})],
["Extract contact details: 'Sam Lee, sam@example.com, 555-0101'",S({name:str,email:str,phone:str})],
["List two planets with their order from the sun.",S({planets:arr(S({name:str,position:int}),{minItems:2,maxItems:2})})],
["Create a product listing for a red bicycle.",S({title:str,price:num,inStock:bool,tags:arr(str,{maxItems:3}),dimensions:S({width:num,height:num})})],
["Translate 'good morning' into Spanish.",S({language:str,translation:str})],
["Should I take an umbrella if it is raining?",S({decision:en("yes","no"),why:str})],
["Create a user account for someone named Ada.",{type:"object",properties:{username:str,admin:bool,nickname:{type:["string","null"]},age:int},required:["username","admin","nickname"],additionalProperties:false}],
["Summarise: 'The meeting moved to Friday because the room was booked.'",S({summary:str,keywords:arr(str,{minItems:1,maxItems:3})})],
["Draw a point.",S({x:num,y:num,label:str})],
["Give a quiz question about water.",S({question:str,options:arr(str,{minItems:4,maxItems:4}),correctIndex:int})],
["Describe the current state of a traffic light.",S({light:S({colour:en("red","amber","green"),blinking:bool}),secondsLeft:int})],
["Order: two lattes and a muffin for Priya, takeaway.",S({customer:str,items:arr(S({name:str,quantity:int,size:en("S","M","L","none")})),takeaway:bool,totalItems:int})],
["Plan a 3 day trip to Kyoto.",S({days:arr(S({day:int,morning:str,afternoon:str}),{minItems:3,maxItems:3}),budget:en("$","$$","$$$")})],
["Triage this bug: 'App crashes when I upload a large photo on Android.'",S({severity:en("P0","P1","P2","P3"),component:en("ui","api","storage","media"),platforms:arr(en("ios","android","web"),{minItems:1}),needsRepro:bool})],
["Parse the date: '3rd of March 2027 at half past four in the afternoon'.",S({year:int,month:int,day:int,hour:int,minute:int})],
["Any allergies mentioned? 'I love pasta and my dog.'",S({allergies:arr(str),hasAllergy:bool})],
["Fill in a form for a used car listing.",S({make:str,model:str,year:int,mileageKm:int,price:num,currency:en("USD","EUR","GBP"),condition:en("poor","fair","good","like new"),features:arr(str,{minItems:2,maxItems:5}),seller:S({name:str,verified:bool,rating:num})})],
["Decide the next action for a robot facing a wall.",{anyOf:[S({action:{const:"turn"},degrees:int}),S({action:{const:"move"},metres:num}),S({action:{const:"stop"},reason:str})]}],
["Make an org chart with a boss and two reports.",S({name:str,role:str,reports:arr(S({name:str,role:str}),{minItems:2,maxItems:2})})],
["Score this password: 'hunter2'.",S({score:en("0","1","2","3","4"),warnings:arr(str,{maxItems:3}),acceptable:bool})],
["Describe the weather politely.",opt({tempC:num,condition:en("SUNNY","RAIN","CLOUD","SNOW"),windKph:int,note:{type:["string","null"]}},["tempC","condition"])],
["He said \"hi\" and left. Quote exactly what he said.",S({quote:str,speaker:{type:["string","null"]}})],
["Give a matrix of 2 by 2 small numbers.",S({rows:arr(arr(int,{minItems:2,maxItems:2}),{minItems:2,maxItems:2})})],
];
