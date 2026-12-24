#!/system/bin/sh
# settings.sh save | apply [test] | restore | show : the only place that touches phone settings.
# save writes the old values to settings.saved BEFORE anything is changed; restore puts them back, checks them, and only then
# removes that file. So as long as settings.saved exists, it holds the owner's values, also after a crash or a reboot; the next
# start and restore.sh both use it. settings.history keeps every saved set for good.
cd "${NPB_DIR:-/data/local/tmp/gemma/npu-battery}" || exit 1
F=settings.saved
KEYS="system/screen_off_timeout system/screen_brightness system/screen_brightness_mode global/stay_on_while_plugged_in"
get() { settings get "${1%%/*}" "${1#*/}"; }
put() { if [ "$2" = null ]; then settings delete "${1%%/*}" "${1#*/}" > /dev/null; else settings put "${1%%/*}" "${1#*/}" "$2"; fi; }
case $1 in
show) for k in $KEYS; do echo "$k $(get $k)"; done ;;
save) # a file left by a broken-off test holds the true old values: put those back first, never overwrite them
  if [ -s $F ]; then sh "$0" restore || exit 1; fi
  : > $F.new; for k in $KEYS; do v=$(get $k) && [ -n "$v" ] || exit 1; echo "$k $v" >> $F.new || exit 1; done
  [ "$(grep -c / $F.new)" = 4 ] || exit 1
  { date; cat $F.new; } >> settings.history; sync; mv $F.new $F && sync ;;
apply) [ -s $F ] || exit 1
  put system/screen_off_timeout 21600000 && put system/screen_brightness_mode 0 && put system/screen_brightness 60 || exit 1
  # cable-in test only: without this the phone's "stay awake while charging" would hide a screen that times out
  if [ "$2" = test ]; then put global/stay_on_while_plugged_in 0 || exit 1; fi
  sleep 1; [ "$(get system/screen_off_timeout)" = 21600000 ] && [ "$(get system/screen_brightness_mode)" = 0 ] && [ "$(get system/screen_brightness)" = 60 ] ;;
restore) [ -s $F ] || { echo "nothing to restore"; exit 0; }
  input keyevent 0 # counts as a touch: otherwise the old, short time-out would switch the screen off this moment
  for try in 1 2 3; do
    while read -r k v; do put $k "$v" < /dev/null; done < $F
    bad=0; while read -r k v; do [ "$k" = system/screen_brightness ] && continue; [ "$(get $k < /dev/null)" = "$v" ] || bad=1; done < $F # automatic brightness moves its own value
    [ $bad = 0 ] && { sync; mv $F settings.last-restored; sync; echo restored; exit 0; }; sleep 1
  done; echo "RESTORE FAILED: set these by hand:"; cat $F; exit 1 ;;
*) echo "usage: settings.sh save|apply|restore|show"; exit 2 ;;
esac
