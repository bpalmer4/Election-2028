#!/bin/zsh
#crontab: 57 6 * * * /Users/bryanpalmer/Election-2028/automated/betting-market-check.sh

# set-up parameters
home=/Users/bryanpalmer
project=Election-2028
working=automated
job=winner  # python -m election.collect <job>

# move to the home directory
cd $home

# activate the uv environment
source $home/$project/.venv/bin/activate

# move to the working directory
cd $project/$working

#initiate the data capture with robust scraper  
python -m election.collect $job >>z-betting-log.log 2>>z-betting-err.log

# Only commit and push if scraper succeeded (exit code 0)
if [ $? -eq 0 ]; then
    cd $home/$project
    git add "betting-data/sportsbet-2028-election-winner.csv"
    git commit -m "betting market update"
    git push
    echo "$(date): Scraper succeeded, data committed" >>automated/winner-log.log
else
    echo "$(date): Scraper failed, no commit made" >>winner-err.log
fi
